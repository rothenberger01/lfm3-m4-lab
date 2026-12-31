"""Cache only the tokenizer's alphabet classification, never prompt or answer data."""
from pathlib import Path
from tokenizers import Tokenizer
import base64,hashlib,json,os,re,zlib
import numpy as np


def build(tokenizer:Path,out:Path):
    model=Tokenizer.from_file(str(tokenizer))
    mask=np.zeros(124893,dtype=bool)
    letters=re.compile("[\u0400-\u04ff]")
    for i in range(mask.size):
        mask[i]=bool(letters.search(model.decode([i])) or
                     (model.id_to_token(i) or "").endswith(("Ð","Ñ")))
    raw=np.packbits(mask).tobytes()
    data={"tokenizer":hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
          "length":mask.size,"marked":int(mask.sum()),
          "raw_sha256":hashlib.sha256(raw).hexdigest(),
          "bitmap_zlib_base64":base64.b64encode(zlib.compress(raw,9)).decode()}
    out.write_text(json.dumps(data,indent=2)+"\n")
    del data["bitmap_zlib_base64"]
    print(json.dumps(data))


if __name__=="__main__":
    build(Path(os.environ["TARGET"])/"tokenizer.json",Path(os.environ["MW"])/"cyrillic.json")
