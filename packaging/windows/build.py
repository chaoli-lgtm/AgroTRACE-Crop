"""Build a local, per-user Windows desktop release from an isolated runtime and wheel."""
import argparse
import hashlib
import html
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid
import xml.etree.ElementTree as ET
import zipfile

from markdown_it import MarkdownIt
from PIL import Image, ImageDraw


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
NAME = "AgroTRACE-Crop"
VERSION = "1.0.0"
UPGRADE = "D1D83CE7-9115-474B-A2BC-6AF244445D16"
LABEL = f"{NAME}-{VERSION}-win-x64"


def icon(path):
    im = Image.new("RGBA", (256, 256))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((3, 3, 253, 253), 53, fill="#123744")
    d.line([(51,198),(128,158),(204,198)],fill="#F0BA54",width=15)
    d.line([(128,158),(128,107)],fill="#FCFAEF",width=11)
    d.polygon([(122,133),(82,128),(58,110),(42,86),(38,60),(76,63),(102,76),(114,94)],fill="#A8DFC0")
    d.polygon([(134,112),(142,78),(157,58),(185,43),(216,38),(211,70),(195,94),(169,108)],fill="#33BEA9")
    d.line([(134,116),(180,73)],fill="#123744",width=6)
    d.line([(120,130),(75,92)],fill="#123744",width=6)
    im.save(path,sizes=[(n,n) for n in (16,24,32,48,64,128,256)])


def manual(dest):
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    chapters = ["README", "docs/windows", "docs/transfer", "docs/retrieval", "docs/potato",
                "docs/wheat", "docs/custom-crop", "docs/diagnostics", "docs/mapping",
                "docs/validation", "docs/validation-wheat", "docs/training-environment",
                "DATA_AVAILABILITY", "packaging/windows/README", "CONTRIBUTING"]
    items, body = [], []
    for i, filename in enumerate(chapters):
        raw = (ROOT / (filename+".md")).read_text(encoding="utf-8-sig")
        title = html.escape(raw.splitlines()[0].strip("# "))
        items.append(f'<a href="#s{i}">{title}</a>')
        def link(m):
            text = m.group(1)
            if "://" in text or text.startswith("#"):
                return m.group(0)
            key = (ROOT / Path(filename).parent / text).resolve().relative_to(ROOT).as_posix()
            if key.endswith(".md") and key[:-3] in chapters:
                key = "#s" + str(chapters.index(key[:-3]))
            return 'href="' + key + '"'
        part = re.sub(r'href="([^"]+)"',link,md.render(raw))
        body.append(f'<section id="s{i}">{part}<a href="#top">Back to contents</a></section>')
    css = """body{margin:0 auto;color:#153548;font:17px/1.59 'Segoe UI',sans-serif;max-width:1000px;padding:28px}
    nav{display:grid;grid-template-columns:1fr 1fr;gap:8px 30px;background:#edf6f5;padding:24px;border-radius:10px}
    a{color:#096962;text-underline-offset:3px}a:hover{color:#a64c16}
    h1{font-size:32px;line-height:1.26}h2{font-size:23px;margin:32px 0 10px}
    header{background:#123744;color:white;padding:22px 30px;font-size:23px;font-weight:bold;border-radius:10px;margin:0 0 14px}
    section{border-top:2px solid #188a7f;margin-top:38px;padding:14px 0}
    table{border-collapse:collapse;display:block;overflow:auto;font-size:15px}
    td,th{padding:9px 13px;text-align:left;border-bottom:1px solid #d6e3e9}th{background:#edf5f5}
    code{font:0.91em/1.5 Consolas,monospace;background:#ecf3f5;padding:2px 4px;overflow-wrap:anywhere}
    pre{background:#113444;color:#e9f4f2;white-space:pre-wrap;padding:16px;border-radius:6px}pre code{background:none;padding:0}
    @media(max-width:735px){nav{display:block}nav a{display:block;padding:6px}}"""
    (dest/"Guide.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AgroTRACE-Crop | Guide</title><style>'+css+'</style><body id="top"><header>AgroTRACE-Crop &nbsp; / &nbsp; Offline guide &nbsp; · &nbsp; '+VERSION+'</header><nav>'+"".join(items)+'</nav>'+"".join(body)+'</body></html>',encoding="utf-8")


def app(runtime, wheel, dest, work):
    if dest.exists():
        raise FileExistsError("Choose a clean output directory.")
    skip = shutil.ignore_patterns("__pycache__","*.pyc","*.whl","bin","tests","direct_url.json","*.egg-info",".ipynb_checkpoints")
    shutil.copytree(runtime, dest/"runtime", ignore=skip)
    with zipfile.ZipFile(wheel) as f:
        f.extractall(dest/"runtime/Lib/site-packages")
    for folder in ("docs","datasets","notebooks","examples"):
        shutil.copytree(ROOT/folder,dest/folder,ignore=skip)
    for name in ("CITATION.cff","README.md","LICENSE","DATA_AVAILABILITY.md","CHANGELOG.md","CONTRIBUTING.md"):
        shutil.copy2(ROOT/name,dest/name)
    shutil.copy2(BASE/"agrotrace.cmd",dest/"agrotrace.cmd")
    art = work/"icon.ico"
    icon(art)
    manual(dest)
    compiler = Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler),"/nologo","/target:winexe","/platform:x64","/optimize+",
                    "/out:"+str(dest/(NAME+".exe")),"/r:System.Windows.Forms.dll",
                    "/r:System.Drawing.dll","/win32icon:"+str(art),str(BASE/"Desktop.cs")],check=True)
    subprocess.run([str(dest/"runtime/python.exe"),"-B","-X","utf8","-m","agrotrace_crop","--version"],check=True)


def installer(wix, dest, work, out):
    e = ET.SubElement
    xml = ET.Element("Wix",xmlns="http://schemas.microsoft.com/wix/2006/wi")
    p = e(xml,"Product",Id="*",Name=NAME,Manufacturer=NAME+" contributors",
          Language="1033",Version=VERSION,UpgradeCode=UPGRADE)
    e(p,"Package",InstallerVersion="500",Compressed="yes",InstallScope="perUser",InstallPrivileges="limited")
    e(p,"MajorUpgrade",DowngradeErrorMessage="A newer version is already installed.")
    e(p,"MediaTemplate",EmbedCab="yes",CompressionLevel="medium")
    e(p,"Icon",Id="AgroTRACE.exe",SourceFile=str(work/"icon.ico"))
    e(p,"Property",Id="ARPPRODUCTICON",Value="AgroTRACE.exe")
    e(p,"UIRef",Id="WixUI_Minimal")
    license_text = (dest/"LICENSE").read_text(encoding="utf-8").replace("\n",r"\par ")
    rtf = work/"license.rtf"
    rtf.write_text(r"{\rtf1\ansi{\fonttbl\f0 Segoe UI;}\f0\fs19 "+license_text+"}",encoding="ascii")
    e(p,"WixVariable",Id="WixUILicenseRtf",Value=str(rtf))
    feature = e(p,"Feature",Id="Complete",Title=NAME,Level="1")
    top = e(p,"Directory",Id="TARGETDIR",Name="SourceDir")
    e(top,"Directory",Id="ProgramMenuFolder")
    local = e(top,"Directory",Id="LocalAppDataFolder")
    dirs = {}
    counter = 0
    for i,(path,folders,files) in enumerate(os.walk(dest)):
        folders.sort()
        folder = Path(path)
        rel = folder.relative_to(dest).as_posix()
        did = "D"+str(i) if i else "INSTALLFOLDER"
        dirs[folder] = e(dirs[folder.parent] if i else local,"Directory",Id=did,Name=folder.name)
        if not files:
            continue
        cid = "C"+str(i)
        uid = str(uuid.uuid5(uuid.UUID(UPGRADE),rel)).upper()
        c = e(dirs[folder],"Component",Id=cid,Win64="yes",Guid=uid)
        e(c,"RegistryValue",Root="HKCU",Key=r"Software\AgroTRACE-Crop\Components",Name=uid,Type="integer",Value="1",KeyPath="yes")
        e(c,"RemoveFolder",Id="R"+str(i),Directory=did,On="uninstall")
        for f in sorted(files):
            counter+=1
            e(c,"File",Id="F"+str(counter),Name=f,Source=str(folder/f))
        if i==0:
            e(c,"Shortcut",Id="StartMenu",Directory="ProgramMenuFolder",Name=NAME,
              Target="[INSTALLFOLDER]"+NAME+".exe",WorkingDirectory=did,Icon="AgroTRACE.exe",IconIndex="0")
        e(feature,"ComponentRef",Id=cid)
    print("Packing",counter,"files",flush=True)
    source = work/"desktop.wxs"
    obj = work/"desktop.wixobj"
    ET.ElementTree(xml).write(source,encoding="utf-8",xml_declaration=True)
    subprocess.run([str(wix/"candle.exe"),"-nologo","-arch","x64","-out",str(obj),str(source)],check=True)
    subprocess.run([str(wix/"light.exe"),"-nologo","-sval","-spdb","-ext",str(wix/"WixUIExtension.dll"),
                    "-out",str(out/(LABEL+".msi")),str(obj)],check=True)


def main():
    parser = argparse.ArgumentParser()
    for key in ("runtime","wheel","wix","output","work"):
        parser.add_argument("--"+key,type=lambda x:Path(x).resolve(),required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    dest = args.work/NAME
    app(args.runtime,args.wheel,dest,args.work)
    installer(args.wix,dest,args.work,args.output)
    shutil.make_archive(str(args.output/(LABEL+"-portable")),"zip",args.work,NAME)
    for artifact in sorted(args.output.glob(LABEL+"*")):
        print(hashlib.sha256(artifact.read_bytes()).hexdigest(),artifact.name)


if __name__=="__main__":
    main()

