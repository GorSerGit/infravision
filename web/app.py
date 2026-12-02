"""Local MVP. Start: python app.py"""
from pathlib import Path
from contextlib import asynccontextmanager
import os, re, sqlite3, csv, io, logging
from threading import Lock
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictInt
from starlette.concurrency import run_in_threadpool
from store import CABINET_TYPES,Store,ROOT,cutoff
from ingest import prepare,analyze_batch,save_batch,PipelineError,MAX_UPLOAD,MAX_TABLE
from pipeline import MockPipeline, Pipeline

store=Store(os.environ.get('INFRAVISION_DATA',str(ROOT/'data')))
mode = os.environ.get('INFRAVISION_MODE', 'demo')
if mode == 'model':
    from model_adapter import InfraVisionPipeline

    pipeline: Pipeline = InfraVisionPipeline()
elif mode == 'demo':
    pipeline = MockPipeline()
else:
    raise ValueError('INFRAVISION_MODE должен быть demo или model')
pipeline_lock=Lock()

def pipeline_info():
    return {'name':type(pipeline).__name__,'is_mock':pipeline.is_mock}

def analyze_and_save(imgs,rows):
    # Serialize access to a shared model; DB writes start only after successful inference.
    with pipeline_lock:
        analyzed=analyze_batch(pipeline,imgs,rows)
    return save_batch(store,imgs,analyzed)

@asynccontextmanager
async def lifespan(app):
    store.ensure_object_types(CABINET_TYPES)
    yield


app=FastAPI(title='InfraVision',docs_url=None,redoc_url=None,lifespan=lifespan)
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')

@app.middleware('http')
async def guard(request:Request,call_next):
    if request.method not in ('GET','HEAD','OPTIONS'):
        origin=request.headers.get('origin')
        if origin and origin not in (f'http://{request.headers.get("host")}',f'https://{request.headers.get("host")}'):
            return JSONResponse({'detail':'Недопустимый источник запроса'},403)
        if request.headers.get('sec-fetch-site')=='cross-site':return JSONResponse({'detail':'Недопустимый источник запроса'},403)
        try:
            if int(request.headers.get('content-length','0'))>MAX_UPLOAD+MAX_TABLE+2*1024*1024:return JSONResponse({'detail':'Слишком большой запрос'},413)
        except ValueError:return JSONResponse({'detail':'Некорректный размер запроса'},400)
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff';response.headers['Referrer-Policy']='strict-origin-when-cross-origin';response.headers['X-Frame-Options']='DENY'
    response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: https://tile.openstreetmap.org; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    return response

@app.get('/')
def index():return FileResponse(ROOT/'static/index.html')

@app.get('/api/snapshot')
def snapshot(date:str|None=None):
    try:return {**store.snapshot(date),'pipeline':pipeline_info()}
    except ValueError:raise HTTPException(400,'Некорректная дата')

@app.get('/api/objects/{object_id}')
def detail(object_id:int,date:str):
    try:
        data=store.snapshot(date);obj=next((o for o in data['items'] if o['id']==object_id),None)
        if not obj:raise HTTPException(404,'Объект не найден на выбранную дату')
        return {'object':obj,'history':store.history(object_id,date)}
    except ValueError:raise HTTPException(400,'Некорректная дата')

class Review(BaseModel):
    status:StrictInt
    damage:str|None=None

@app.post('/api/observations/{obs_id}/review')
def review(obs_id:int,body:Review):
    try:store.review(obs_id,body.status,body.damage or None)
    except KeyError:raise HTTPException(404,'Наблюдение не найдено')
    except ValueError as e:raise HTTPException(400,str(e))
    return {'ok':True}

@app.get('/media/{kind}/{name}')
def media(kind:str,name:str):
    if kind not in ('images','masks') or not re.fullmatch(r'[a-zA-Z0-9_-]+\.(jpg|jpeg|png)',name):raise HTTPException(404)
    folder=store.root/kind;p=folder/name
    if folder.is_symlink() or p.is_symlink() or not p.is_file():raise HTTPException(404)
    return FileResponse(p,media_type='image/png' if name.endswith('.png') else 'image/jpeg',headers={'Cache-Control':'private, max-age=3600'})

@app.get('/api/import/template')
def template():
    return Response('filename,external_id,type_code,latitude,longitude,address,status,damage,confidence,captured_at,cabinet_subtype\nexample.jpg,NEW-001,tksh,55.75,37.62,Пример адреса,,,,,\n',media_type='text/csv; charset=utf-8',headers={'Content-Disposition':'attachment; filename="import_template.csv"'})

async def import_files(day,photos,metadata,commit):
    if len(photos)>1000:raise HTTPException(400,'Максимум 1000 файлов')
    raw=[];total=0
    try:
        for f in photos:
            b=await f.read(MAX_UPLOAD-total+1);total+=len(b)
            if total>MAX_UPLOAD:raise ValueError('Фотографии и архивы: максимум 64 МБ')
            raw.append((f.filename or '',b))
        table=await metadata.read(MAX_TABLE+1)
        if len(table)>MAX_TABLE:raise ValueError('Таблица: максимум 4 МБ')
        imgs,rows,result=await run_in_threadpool(prepare,store,day,raw,(metadata.filename or '',table))
        if commit:
            if result['errors'] or not rows:raise HTTPException(422,{'message':'Исправьте ошибки импорта','validation':result})
            result['saved']=await run_in_threadpool(analyze_and_save,imgs,rows)
        result['pipeline']=pipeline_info()
        return result
    except PipelineError as e:
        logging.getLogger(__name__).exception('Pipeline failed')
        raise HTTPException(500,str(e))
    except ValueError as e:raise HTTPException(400,str(e))
    except HTTPException:raise
    except Exception:raise HTTPException(400,'Не удалось обработать файлы. Проверьте формат и содержимое.')
    finally:
        for f in photos:await f.close()
        await metadata.close()

@app.post('/api/import/preview')
async def preview(date:str=Form(...),photos:list[UploadFile]=File(...),metadata:UploadFile=File(...)):
    return await import_files(date,photos,metadata,False)

@app.post('/api/import/commit')
async def commit(date:str=Form(...),photos:list[UploadFile]=File(...),metadata:UploadFile=File(...)):
    return await import_files(date,photos,metadata,True)

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('PORT','8080')))
