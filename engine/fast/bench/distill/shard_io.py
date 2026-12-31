"""Version 1 shard format. Numeric arrays only. No pickle or object loading."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

import numpy as np
from teacher_native import bf,EOS,VOCAB


LIMIT=4_000_000_000
TASK=Path(os.environ.get("LFM4_TRAIN_ROOT", str(Path.cwd() / ".calibration")))
FIELDS=("version","prompt_len","output_len","tokens","taps","top_ids","top_bits")


def validate(item,*,k=None,prompt=None,cap=None):
    if set(item)!=set(FIELDS):
        raise ValueError("Unexpected NPZ schema")
    p,n=int(item["prompt_len"]),int(item["output_len"])
    if int(item["version"])!=1 or p<1 or n<1 or p+n>4096:
        raise ValueError(("Invalid sequence lengths",p,n))
    if k is None:
        k=item["top_ids"].shape[-1]
    if not 16<=k<=32:
        raise ValueError("Expected 16 to 32 teacher columns")
    for key,shape,dtype in (
        ("version",(),np.int32),("prompt_len",(),np.int32),("output_len",(),np.int32),
        ("tokens",(p+n,),np.int32),("taps",(p+n-1,5,2048),np.uint16),
        ("top_ids",(n-1,k),np.int32),("top_bits",(n-1,k),np.uint16)):
        x=np.asarray(item[key])
        if x.shape!=shape or x.dtype!=dtype:
            raise ValueError((key,x.shape,x.dtype))
    tokens=item["tokens"]
    top=item["top_ids"]
    if prompt is not None and not np.array_equal(tokens[:p],prompt):
        raise ValueError("This shard belongs to a different synthetic prompt")
    if cap is not None and (n>cap or (n<cap and int(tokens[-1])!=EOS)):
        raise ValueError("Unexpected answer length for the configured cap")
    if np.any(tokens[p:-1]==EOS):
        raise ValueError("A nonfinal answer token is EOS")
    if not np.array_equal(top[:,0],tokens[p+1:]):
        raise ValueError("Teacher labels are not shifted by exactly one token")
    if np.any((tokens<0)|(tokens>=VOCAB)) or np.any((top<0)|(top>=VOCAB)):
        raise ValueError("Token outside the 128000-row vocabulary")
    if np.any(np.diff(np.sort(top,axis=-1),axis=-1)==0):
        raise ValueError("Duplicate teacher candidate")
    z=bf(item["top_bits"])
    if not np.isfinite(z).all() or np.any(np.diff(z[:,1:],axis=-1)>0):
        raise ValueError("Invalid order or nonfinite teacher values")
    h=item["taps"]
    if np.any((h&0x7f80)==0x7f80) or np.any(~np.any(h!=0,axis=-1)):
        raise ValueError("Missing or nonfinite hidden states")
    return p,n,k


def read_shard(path,**kw):
    # Bound the expanded size before NumPy parses an existing archive.
    with zipfile.ZipFile(path,"r") as z:
        files=z.infolist()
        if (len(files)!=len(FIELDS) or set(f.filename for f in files)!={k+".npy" for k in FIELDS}
                or sum(f.file_size for f in files)>96*1024**2):
            raise ValueError("Unexpected or oversized teacher archive")
    with np.load(path,allow_pickle=False) as z:
        item={key:z[key] for key in FIELDS}
    validate(item,**kw)
    return item


def serialize(item,level):
    out=io.BytesIO()
    mode=zipfile.ZIP_DEFLATED if level else zipfile.ZIP_STORED
    with zipfile.ZipFile(out,"w",compression=mode,compresslevel=level or None) as z:
        for name in FIELDS:
            arr=io.BytesIO()
            np.lib.format.write_array(arr,np.asarray(item[name]),allow_pickle=False)
            info=zipfile.ZipInfo(name+".npy",date_time=(1980,1,1,0,0,0))
            info.external_attr=0o600<<16
            z.writestr(info,arr.getvalue(),compress_type=mode,compresslevel=level or None)
    return out.getvalue()


def allocated(path):
    st=path.stat()
    return max(st.st_size,getattr(st,"st_blocks",0)*512)


def check_mount():
    if not TASK.is_absolute() or not TASK.is_dir() or TASK==Path("/"):
        raise RuntimeError("Use an existing absolute path to the training scratch folder")
    if TASK.parts[1:2]==("Volumes",):
        mount=Path(*TASK.parts[:3])
        if len(TASK.parts)<4 or not mount.is_mount() or mount.is_symlink():
            raise RuntimeError("The physical training volume is unavailable")
    if TASK.resolve()!=TASK or not os.access(TASK,os.W_OK):
        raise RuntimeError("Require a writable, non-symlinked task directory")


def apple_metadata(path):
    # exFAT stores Finder extended attributes as small AppleDouble files.
    # Only tolerate actual metadata paired with a real entry, never links.
    if not path.name.startswith("._") or path.is_symlink() or not path.is_file():
        return False
    target=path.with_name(path.name[2:])
    if target.is_symlink() or not target.exists():
        return False
    with path.open("rb") as f:
        return f.read(8)==bytes.fromhex("0005160700020000")


def footprint(path):
    sidecar=path.with_name("._"+path.name)
    return allocated(path)+(allocated(sidecar) if apple_metadata(sidecar) else 0)


class Store:
    def __init__(self,destination,limit=LIMIT):
        check_mount()
        self.root=Path(destination).absolute()
        if self.root.parent!=TASK or self.root.is_symlink() or self.root.resolve().parent!=TASK:
            raise ValueError("Use an immediate, non-symlinked child of the training scratch directory")
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+",self.root.name):
            raise ValueError("Invalid destination directory name")
        self.limit=min(limit,LIMIT)
        self.used=0
        if self.root.exists():
            for path in self.root.iterdir():
                if apple_metadata(path):
                    self.used+=allocated(path)
                    continue
                if path.is_symlink() or path.name not in ("meta.json","train","val",".collector.lock"):
                    raise ValueError("Refusing to mix the dataset with unrelated files")
                if path.name in ("train","val"):
                    for child in path.iterdir():
                        if apple_metadata(child):
                            self.used+=allocated(child)
                            continue
                        if (child.is_symlink() or not child.is_file()
                                or not re.fullmatch(r"\d{6}\.npz",child.name)):
                            raise ValueError("Unexpected file in the shard directory")
                        self.used+=allocated(child)
                else:
                    self.used+=allocated(path)
        self.initial_free=shutil.disk_usage(TASK).free
        self.cluster=max(4096,os.statvfs(TASK).f_frsize)

    def budget(self,extra):
        check_mount()
        need=(extra+self.cluster-1)//self.cluster*self.cluster
        if self.used+need>self.limit:
            raise RuntimeError("Dataset byte limit reached. Existing validated shards are preserved.")
        if shutil.disk_usage(TASK).free<need+512*1024**2:
            raise RuntimeError("Insufficient free space for the next training shard")

    def __enter__(self):
        import fcntl
        self.budget(4096)
        self.root.mkdir(exist_ok=True,mode=0o700)
        self.lock=(self.root/".collector.lock").open("ab")
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except Exception:
            self.lock.close()
            raise
        for split in ("train","val"):
            (self.root/split).mkdir(exist_ok=True,mode=0o700)
        return self

    def __exit__(self,*exc):
        self.lock.close()

    def meta(self,record):
        path=self.root/"meta.json"
        if path.exists():
            old=json.loads(path.read_text())
            # Ignore macOS AppleDouble metadata accidentally included by the
            # first collector on exFAT, never a model/config/tokenizer file.
            old["weights"]={k:v for k,v in old["weights"].items() if not k.startswith("._")}
            if old!=record:
                raise ValueError("Model, template, top-k or token cap differs from the existing corpus")
            return
        if any(self.root.glob("*/*.npz")):
            raise ValueError("Missing dataset metadata for existing shards")
        payload=(json.dumps(record,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
        self.budget(len(payload)+self.cluster)
        with path.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        self.used+=footprint(path)

    def output(self,split,index):
        if split not in ("train","val") or not 0<=index<1_000_000:
            raise ValueError("Unknown corpus partition")
        return self.root/split/f"{index:06d}.npz"

    def put(self,split,index,item,compression):
        path=self.output(split,index)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        payload=serialize(item,compression)
        self.budget(len(payload)+self.cluster)
        stage=path.with_suffix(".npz.part")
        # The filename used by readers appears only after a complete
        # round-trip check, with no replacements of pre-existing shards.
        with stage.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        check=read_shard(stage)
        if not all(np.array_equal(check[k],item[k]) for k in FIELDS):
            raise ValueError("Shard failed byte-for-byte verification")
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        stage.rename(path)
        self.used+=footprint(path)
        return dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
