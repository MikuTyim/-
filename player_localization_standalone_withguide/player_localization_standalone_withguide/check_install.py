"""Verify an exported package, optionally run a synthetic web-only smoke test."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf8'))
    for item in manifest['files']:
        path = ROOT/item['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise RuntimeError('Package file missing or modified: '+item['path'])
    for name in ('cv2','numpy','PIL','psutil','requests','Crypto','rapidocr_onnxruntime','onnxruntime'):
        importlib.import_module(name)
    if sys.platform=='win32':
        importlib.import_module('windows_capture')
    sys.path.insert(0,str(ROOT/'wz_python_tool'))
    for name in manifest['modules']:
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(ROOT):
            raise RuntimeError('Import escaped the standalone package: '+name)
    print(f"Integrity and {len(manifest['modules'])} local module imports: OK",flush=True)
    if not args.smoke:
        return
    from player_localization_lab.server import Runtime, make_server
    with tempfile.TemporaryDirectory(prefix='player_lab_smoke_') as folder:
        runtime = Runtime(demo=True,config_path=Path(folder)/'config.json')
        server = make_server(runtime,0)
        worker = threading.Thread(target=server.serve_forever,daemon=True)
        runtime.start()
        worker.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            for endpoint in ('/','/app.js','/calibration.js','/resources.js','/onboarding.js','/style.css','/api/state'):
                with urllib.request.urlopen(url+endpoint,timeout=5) as response:
                    if response.status!=200 or not response.read():
                        raise RuntimeError('Empty/failed endpoint: '+endpoint)
            deadline = time.monotonic()+8
            while runtime.preview() is None and time.monotonic()<deadline:
                time.sleep(.05)
            with urllib.request.urlopen(url+'/api/frame',timeout=5) as response:
                if response.headers.get_content_type()!='image/jpeg' or not response.read().startswith(b'\xff\xd8'):
                    raise RuntimeError('Demo preview is not a JPEG')
            print('Synthetic web/preview smoke: OK (no game capture or input)',flush=True)
        finally:
            runtime.close()
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


if __name__=='__main__':
    main()
