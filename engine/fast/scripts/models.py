"""Only explicit --fetch downloads pinned, check-summed public weights."""
from pathlib import Path
import os,sys,hashlib,argparse,json,subprocess,shutil

ROOT=Path(__file__).resolve().parents[1]
LOCK=json.loads((ROOT/"models.lock.json").read_text())
LOCAL_TEMPLATE="f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
PATHS={"target":"TARGET","draft":"DFLASH","vocab":"FREQ","llama":"GG_MODEL",
       "draft-hf":"DFLASH_FULL","dspark":"DSPARK","dspark-q4":"DSPARK_GGUF"}

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def existing(key,name):
    path=Path(os.environ[PATHS[key]])
    return path/name if key in ("target","draft-hf","dspark") else path

def check(p,spec,allow_local=False):
    if p.name=="chat_template.jinja" and allow_local and sha(p)==LOCAL_TEMPLATE:
        print("local template",p.name,LOCAL_TEMPLATE);return
    if p.stat().st_size!=spec["size"]:raise RuntimeError(f"Wrong size: {p}")
    if sha(p)!=spec["sha256"]:raise RuntimeError(f"SHA-256 mismatch: {p}")

def fetch(p,key,name,spec):
    info=LOCK[key]
    base=("https://raw.githubusercontent.com/"+info["repository"]+"/" if key=="vocab" else
          "https://huggingface.co/"+info["repository"]+"/resolve/")
    url=base+info["revision"]+"/"+name
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.is_symlink() or p.exists():raise FileExistsError(p)
    tmp=p.with_name(p.name+".part")
    if tmp.is_symlink() or tmp.exists():raise FileExistsError(f"Inspect existing partial file: {tmp}")
    print("fetch",url,flush=True)
    subprocess.run(["curl","-fL","--retry","2","--max-time","1200","--output",str(tmp),url],check=True)
    check(tmp,spec)
    if p.exists() or p.is_symlink():raise FileExistsError(p)
    tmp.rename(p)

def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("components",nargs="*",default=["target","draft","vocab"])
    p.add_argument("--root",type=Path,help="Use an isolated model directory")
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--allow-tested-template",action="store_true")
    p.add_argument("--list",action="store_true")
    a=p.parse_args()
    if a.list:
        for k,v in LOCK.items():
            print(k,v["repository"],v["revision"],sum(info["size"] for info in v["files"].values()))
        return
    if a.fetch and not a.root:p.error("--fetch requires --root")
    queue=[]
    for key in ("target","draft","vocab","llama","dspark","dspark-q4","draft-hf") if a.components==["all"] else a.components:
        if key not in LOCK:p.error(f"Unknown component {key}")
        for name,spec in LOCK[key]["files"].items():
            dest=a.root/key/name if a.root else existing(key,name)
            if dest.is_file():
                check(dest,spec,a.allow_tested_template);print("ok",key,name,flush=True)
            else:queue.append((dest,key,name,spec))
    if not queue:return
    if not a.fetch:sys.exit("Missing files\n"+"\n".join(str(q[0]) for q in queue))
    if str(a.root.absolute()).startswith("/Volumes/") and not Path("/Volumes",a.root.absolute().parts[2]).is_mount():
        sys.exit("Volume is not mounted")
    a.root.mkdir(parents=True,exist_ok=True)
    amount=sum(q[3]["size"] for q in queue)
    if shutil.disk_usage(a.root).free<amount+2*1024**3:sys.exit("Not enough free space")
    print(f"Download size {amount} bytes",flush=True)
    for job in queue:fetch(*job)
if __name__=="__main__":main()
