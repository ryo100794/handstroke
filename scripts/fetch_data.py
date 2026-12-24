#!/usr/bin/env python3
"""Fetch publicly licensed reference data at pinned source checksums."""
from pathlib import Path
import urllib.request
from handstroke.jpstroke import download,sha256
COMMIT='eb972ca751cc6c2dc6c7250a8ce29f08975876e4'
BASE='https://raw.githubusercontent.com/hiroyuki-komatsu/tomoe_data/'+COMMIT+'/'
FILES={'all.tdic':'41d50c6ae4df24bac0c53f9ddc8a3d1eb96e436c4ab544b8c5b9b61dc267e8f4','LICENSE':'658db76865743b3d619c69b756a7450565c56fd3b9cfab5537a0f9b1245b896c','README.md':'dacf375e2e6e89fbfc19e30f09a9236f38051d23c0307cee2ddc7c2d53795a54'}
def main():
    download('kanjivg.zip')
    d=Path('independent_data');d.mkdir(exist_ok=True)
    for filename,want in FILES.items():
        final=d/filename
        if not final.exists():
            part=final.with_suffix(final.suffix+'.part')
            try:
                with urllib.request.urlopen(BASE+filename,timeout=60) as src:
                    part.write_bytes(src.read())
                if sha256(part)!=want:raise ValueError('checksum mismatch '+filename)
                part.replace(final)
            finally:
                if part.exists():part.unlink()
        if sha256(final)!=want:raise ValueError('checksum mismatch '+filename)
        print(filename,want)
if __name__=='__main__':main()
