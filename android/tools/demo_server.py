#!/usr/bin/env python3
"""Local API contract simulator; not a production server."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from datetime import datetime
from uuid import UUID
import json, os, math, tempfile

KEY = os.environ.get('DEMO_API_KEY', 'local-test-key')
USER = os.environ.get('DEMO_USER', 'employee-001')
ROOT = Path(os.environ.get('DEMO_STORAGE', 'demo_uploads'))

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        b=json.dumps(payload,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def auth(self):
        return self.headers.get('X-API-Key')==KEY or self.headers.get('Authorization')=='Bearer '+KEY
    def do_GET(self):
        if self.path!='/api/auth/me': return self.reply(404,{'error':'not found'})
        if not self.auth(): return self.reply(401,{'error':'invalid key'})
        return self.reply(200,{'user':USER})
    def do_POST(self):
        if self.path!='/api/photos': return self.reply(404,{'error':'not found'})
        if not self.auth(): return self.reply(401,{'error':'invalid key'})
        try:
            size=int(self.headers.get('Content-Length','0'));ctype=self.headers.get('Content-Type','')
            if not 0<size<=50*1024*1024 or not ctype.startswith('multipart/form-data;'): raise ValueError('bad body')
            msg=BytesParser(policy=default).parsebytes(('Content-Type: '+ctype+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+self.rfile.read(size))
            parts={p.get_param('name',header='content-disposition'):p for p in msg.iter_parts()}
            if set(parts)!={'file','long','lat','compass','date','user'}: raise ValueError('bad fields')
            fields={k:p.get_payload(decode=True).decode('utf-8') for k,p in parts.items() if k!='file'}
            if fields['user']!=USER: return self.reply(403,{'error':'wrong user'})
            lat,lon=float(fields['lat']),float(fields['long']);compass=float(fields['compass']) if fields['compass'] else None
            if not (-90<=lat<=90 and -180<=lon<=180 and (compass is None or 0<=compass<360)): raise ValueError('invalid GPS or compass')
            if datetime.fromisoformat(fields['date'].replace('Z','+00:00')).tzinfo is None: raise ValueError('missing timezone')
            file=parts['file'];name=file.get_filename();uid=str(UUID(name.removeprefix('photo_').removesuffix('.png')))
            if name!=f'photo_{uid}.png' or self.headers.get('Idempotency-Key') not in (None,uid): raise ValueError('invalid photo UUID')
            png=file.get_payload(decode=True)
            if file.get_content_type()!='image/png' or not png.startswith(b'\x89PNG\r\n\x1a\n'): raise ValueError('expected PNG')
            ROOT.mkdir(parents=True,exist_ok=True);dest=ROOT/uid
            # One directory per accepted UUID; replace nothing on duplicate.
            if dest.is_dir(): return self.reply(200,{'photo_uuid':uid,'duplicate':True})
            with tempfile.TemporaryDirectory(dir=ROOT) as td:
                temp=Path(td)/uid;temp.mkdir();(temp/name).write_bytes(png);(temp/'metadata.json').write_text(json.dumps(fields,ensure_ascii=False,indent=2),encoding='utf-8')
                try:temp.rename(dest)
                except OSError:
                    if dest.is_dir(): return self.reply(200,{'photo_uuid':uid,'duplicate':True})
                    raise
            return self.reply(201,{'photo_uuid':uid})
        except (ValueError,TypeError,AttributeError,UnicodeError,KeyError) as e: return self.reply(400,{'error':str(e)})
        except OSError: return self.reply(500,{'error':'storage error'})

if __name__=='__main__':
    port=int(os.environ.get('PORT','8080'))
    print(f'Demo API on port {port}; user={USER}. HTTP only for local testing.',flush=True)
    ThreadingHTTPServer(('0.0.0.0',port),Handler).serve_forever()
