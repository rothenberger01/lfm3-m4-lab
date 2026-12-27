"""Local-only preview of the generated HTML. Does not serve the project directory."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parents[2]
FILE=HOME/'docs'/'agentbench.html' if '--final' in sys.argv else HOME/'work'/'agentbench-preview.html'

class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        if self.path not in ('/','/agentbench.html'):
            self.send_error(404)
            return
        data=FILE.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

if __name__=='__main__':
    srv=ThreadingHTTPServer(('127.0.0.1',0),Page)
    print('http://127.0.0.1:'+str(srv.server_port),flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
