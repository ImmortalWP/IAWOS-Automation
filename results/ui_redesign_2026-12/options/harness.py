"""Runs the GUI off-screen on a temp copy of the DB with a fake engine; screenshots each page."""
import sys, os, shutil, tempfile, ctypes, time, threading
from ctypes import wintypes
ROOT = r"C:\Users\Immortal\Desktop\1\IAWOS-Automation"
sys.path.insert(0, ROOT)
from collections import deque
import random, math
from database import db
tmp = tempfile.mkdtemp(); shutil.copy(os.path.join(ROOT,"database","iawos.db"), tmp+"/t.db"); db.DB_PATH = tmp+"/t.db"
from core.orchestrator import WorkflowOrchestrator
from core.nlp import NLPProcessor, normalize_text, extract_entities
class Engine:
    def __init__(s): s.config={}; s.active_timer=None; s.calls=[]
    def execute_with_message(s,a,p):
        s.calls.append(a); time.sleep(.05)
        if a=="start_timer": s.active_timer={"remaining":p.get("duration_seconds",1500),"paused":False,"label":p.get("label","")}
        if a=="stop_timer": s.active_timer=None
        if a in("pause_timer","resume_timer") and s.active_timer: s.active_timer["paused"]=a=="pause_timer"
        if p.get("app")=="notion": return False,"notion not found"
        return True,"ok"
class Clf:
    mode="bert"; bert_model=1
    def predict(s,t,e=None,return_method=False):
        from core.command_rules import __dict__ as d
        t=t.lower()
        m={"stop study":"STOP_STUDY_SESSION","pause study":"PAUSE_STUDY_SESSION","resume study":"RESUME_STUDY_SESSION","study":"STUDY_WORKFLOW","coding":"CODING_WORKFLOW","assign":"ASSIGNMENT_WORKFLOW","break":"BREAK_WORKFLOW","end session":"END_SESSION","pause":"PAUSE_SESSION","resume":"RESUME_SESSION","google":"OPEN_GOOGLE"}
        for k,v in m.items():
            if k in t: return v,0.96,"BERT"
        return "UNKNOWN",0.31,"BERT"
class Asr:
    is_available=True; is_recording=False
    def __init__(s): s.levels=deque(maxlen=64); s._stop=threading.Event()
    def request_stop(s): s._stop.set()
    def record_audio(s,d=6):
        s._stop.clear(); s.levels.clear(); time.sleep(.5); s.is_recording=True; d=3.2; t=time.time()
        while time.time()-t<d and not s._stop.is_set():
            s.levels.append(abs(.05*math.sin(time.time()*3)*random.random())+.003); time.sleep(.03)
        s.is_recording=False
        return 1
    def transcribe(s,a): time.sleep(.6); return "start study session"
    def listen_and_transcribe(s,duration=6): return s.transcribe(s.record_audio(duration))
def make(cls_factory):
    import json
    cfg=json.load(open(os.path.join(ROOT,"config.json")))
    e=Engine(); o=WorkflowOrchestrator(e); 
    app=cls_factory(asr=Asr(),nlp=None,classifier=Clf(),orchestrator=o,config=cfg,config_path=tmp+"/config.json")
    import tkinter as tk
    app.attributes('-alpha',0.01); app.update_idletasks()
    h=u.GetAncestor(app.winfo_id(),2); u.SetWindowPos(h,1,0,0,0,0,0x13)
    print('scale',app._get_window_scaling(),app.winfo_screenwidth(),app.winfo_screenheight())
    return app
def pump(app,sec):
    app.after(int(sec*1000),app.quit); app.mainloop()
u=ctypes.windll.user32; g=ctypes.windll.gdi32
def shot(app,path):
    from PIL import Image
    app.update_idletasks(); app.update()
    h=u.GetAncestor(app.winfo_id(),2); r=wintypes.RECT(); u.GetWindowRect(h,ctypes.byref(r)); w,hh=r.right-r.left,r.bottom-r.top
    dc=u.GetWindowDC(h); m=g.CreateCompatibleDC(dc); b=g.CreateCompatibleBitmap(dc,w,hh); g.SelectObject(m,b)
    u.PrintWindow(h,m,2)
    class B(ctypes.Structure): _fields_=[("s",wintypes.DWORD),("w",wintypes.LONG),("h",wintypes.LONG),("p",wintypes.WORD),("bc",wintypes.WORD),("c",wintypes.DWORD),("si",wintypes.DWORD),("x",wintypes.LONG),("y",wintypes.LONG),("u",wintypes.DWORD),("i",wintypes.DWORD)]
    bi=B(40,w,-hh,1,32,0,0,0,0,0,0); buf=ctypes.create_string_buffer(w*hh*4); g.GetDIBits(m,b,0,hh,buf,ctypes.byref(bi),0)
    Image.frombuffer("RGB",(w,hh),buf,"raw","BGRX",0,1).save(path); print(path,w,hh)
