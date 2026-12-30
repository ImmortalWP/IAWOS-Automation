import sys,os; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S)
from harness import *
import customtkinter as ctk, tkinter as tk
V=sys.argv[1]
from ui import theme
P={ # charcoal+orange, light+blue, navy+teal top nav, warm white+red
"1":dict(board="#1B1C1F",board_deep="#141517",raised="#303238",raised_hover="#3B3E45",line="#36383E",chalk="#F4F3F0",dust="#B9BABE",faint="#8E9096",yellow="#FF8A3D",yellow_hover="#FFA061",ink="#1B1C1F",pink="#FF8F8F",pink_hover="#4A3034",card="#25272B"),
"2":dict(board="#E9EEF4",board_deep="#FFFFFF",raised="#EDF1F6",raised_hover="#DDE5EF",line="#D5DDE7",chalk="#14213A",dust="#4C5B74",faint="#68768D",yellow="#1D5FD1",yellow_hover="#1750B4",ink="#FFFFFF",pink="#C2352B",pink_hover="#F8E1DE",card="#FFFFFF"),
"3":dict(board="#0F1B2D",board_deep="#0F1B2D",raised="#243752",raised_hover="#2E4566",line="#2B3E5A",chalk="#F2F6FB",dust="#AFBED2",faint="#8597B0",yellow="#3FD0C0",yellow_hover="#6BE0D3",ink="#0B1625",pink="#FF9C8F",pink_hover="#4A3440",card="#18283F"),
"4":dict(board="#FAF9F7",board_deep="#FAF9F7",raised="#ECEAE6",raised_hover="#DFDCD6",line="#D9D6D0",chalk="#191817",dust="#55524E",faint="#74706A",yellow="#D7263D",yellow_hover="#B81D32",ink="#FFFFFF",pink="#B3261E",pink_hover="#F6DEDC",card="#191817"),
}[V]
theme.COLORS.update(P); C=theme.COLORS
light=V in "24"
from ui import widgets
widgets.chalk=lambda m,wear=1:m
import gui.main_window as M
_m=ctk.set_appearance_mode; ctk.set_appearance_mode=lambda *_:_m("light" if light else "dark")
class Demo(M.IAWOSApp):
    def card(self,parent,color=None,r=12):
        c=ctk.CTkFrame(parent,fg_color=color or C["card"],corner_radius=r,border_width=1 if light and not color else 0,border_color=C["line"]); return c
    def inner(self,card,x=20,y=18):
        b=self._box(card); b.pack(fill="both",expand=True,padx=x,pady=y); return b
    def _build_navigation(self):
        if V!="3": return super()._build_navigation()
        nav=ctk.CTkFrame(self,height=64,fg_color=C["board"],corner_radius=0); nav.pack(fill="x"); nav.pack_propagate(False)
        self._text(nav,"IAWOS","brand").pack(side="left",padx=(32,28))
        self.nav_buttons,self.nav_marks={},{}
        for pid,l in M.PAGES:
            if not pid: continue
            f=self._box(nav); f.pack(side="left",fill="y")
            m=ctk.CTkFrame(f,height=4,width=20,fg_color="transparent",corner_radius=0); m.pack(side="bottom",fill="x",padx=12)
            b=ctk.CTkButton(f,text=l,width=20,font=theme.FONTS["body"],fg_color="transparent",hover_color=C["raised"],text_color=C["dust"],command=lambda p=pid:self._set_page(p)); b.pack(expand=True)
            self.nav_buttons[pid],self.nav_marks[pid]=b,m
        self.tts_switch=ctk.CTkSwitch(nav,text="Spoken replies",font=theme.FONTS["small"],text_color=C["dust"],fg_color=C["line"],progress_color=C["dust"],button_color=C["chalk"],switch_width=36,switch_height=18); self.tts_switch.select(); self.tts_switch.pack(side="right",padx=32)
    def log(self,p,**k):
        self._text(p,"Transcription log","heading").pack(fill="x",pady=(0,6))
        s=self._scroller(p,height=60); s.pack(fill="both",expand=True)
        self.log_box=M.CommandLog(s,row_height=30,clock_width=58,code_width=210); self.log_box.pack(fill="x",padx=(0,8))
    def _workflow_tiles(self,parent,cols,color=None):
        row=self._box(parent); self.workflow_status_labels={}
        for i,(intent,name,phrase,opens) in enumerate(M.WORKFLOWS):
            c=self.card(row,color); c.grid(row=i//cols,column=i%cols,sticky="nsew",padx=(0 if i%cols==0 else 6,0 if i%cols==cols-1 else 6),pady=(0 if i<cols else 12,0)); row.grid_columnconfigure(i%cols,weight=1,uniform="w"); row.grid_rowconfigure(i//cols,weight=1)
            self._text(c,name,"name").pack(fill="x",padx=16,pady=(13,2)); self._text(c,f"“{phrase}”","small","dust").pack(fill="x",padx=16)
            s=self._text(c,opens,"small","faint"); s.pack(fill="x",padx=16,pady=(2,13)); self.workflow_status_labels[intent]=(s,opens); self._show_workflow_status(intent)
        return row
    def _render_dashboard(self):
        h=self.page_host; tiles=None
        if V=="1":   # sidebar, voice card over tiles and log, right column of cards
            side=self._box(h,width=300); side.pack(side="right",fill="y",padx=(0,24),pady=24); side.pack_propagate(False)
            main=self._box(h); main.pack(fill="both",expand=True,padx=(24,16),pady=24)
            c=self.card(main); c.pack(fill="x"); self._build_voice_stage(self.inner(c,24,20))
            self._workflow_tiles(main,4).pack(fill="x",pady=16)
            c=self.card(main); c.pack(fill="both",expand=True); self.log(self.inner(c))
            for i,(f,e) in enumerate(((self._build_session_panel,0),(self._build_today,0),(self._build_tasks_panel,1))):
                c=self.card(side); c.pack(fill="both" if e else "x",expand=bool(e),pady=(0 if i==0 else 16,0)); f(self.inner(c))
        if V=="2":   # two halves: voice and timer on top, three cards under
            g=self._box(h); g.pack(fill="both",expand=True,padx=24,pady=24)
            for k,w in ((0,30),(1,42),(2,28)): g.grid_columnconfigure(k,weight=w,uniform="g")
            g.grid_rowconfigure(1,weight=1)
            c=self.card(g); c.grid(row=0,column=0,columnspan=2,sticky="nsew",padx=(0,16)); self._build_voice_stage(self.inner(c,24,20))
            c=self.card(g); c.grid(row=0,column=2,sticky="nsew"); b=self.inner(c); self._build_session_panel(b); self._rule(b,pady=14); self._build_today(b)
            t=self._box(g); t.grid(row=1,column=0,sticky="nsew",pady=(16,0),padx=(0,16)); self._workflow_tiles(t,1).pack(fill="both",expand=True)
            c=self.card(g); c.grid(row=1,column=1,sticky="nsew",pady=(16,0),padx=(0,16)); self.log(self.inner(c)); self.log_box.code_width=190
            c=self.card(g); c.grid(row=1,column=2,sticky="nsew",pady=(16,0)); self._build_tasks_panel(self.inner(c))
        if V=="3":   # top menu, centred voice, cards under
            top=self._box(h); top.pack(fill="x",padx=150,pady=(14,18)); self._build_voice_stage(top)
            g=self._box(h); g.pack(fill="both",expand=True,padx=32,pady=(0,20)); g.grid_rowconfigure(0,weight=1)
            for k,w in ((0,25),(1,47),(2,28)): g.grid_columnconfigure(k,weight=w,uniform="g")
            l=self._box(g); l.grid(row=0,column=0,sticky="nsew",padx=(0,16))
            c=self.card(l); c.pack(fill="x"); self._build_session_panel(self.inner(c))
            c=self.card(l); c.pack(fill="both",expand=True,pady=(16,0)); self._build_today(self.inner(c))
            c=self.card(g); c.grid(row=0,column=1,sticky="nsew",padx=(0,16)); self.log(self.inner(c))
            r=self._box(g); r.grid(row=0,column=2,sticky="nsew"); self._workflow_tiles(r,2).pack(fill="x")
            c=self.card(r); c.pack(fill="both",expand=True,pady=(16,0)); self._build_tasks_panel(self.inner(c))
        if V=="4":   # open page, only the running session sits on a solid black card
            side=self._box(h,width=290); side.pack(side="right",fill="y",padx=(0,32),pady=28); side.pack_propagate(False)
            main=self._box(h); main.pack(fill="both",expand=True,padx=(32,32),pady=(28,0)); self._build_voice_stage(main)
            self._workflow_tiles(main,4,C["raised"]).pack(fill="x",pady=20); self.log(main)
            c=self.card(side,C["card"],14); c.pack(fill="x"); self._build_session_panel(self.inner(c,22,20)); self.black=True
            t=self._box(side); t.pack(fill="both",expand=True,pady=(24,0)); self._build_today(t); self._rule(t,pady=18); self._build_tasks_panel(t)
        self._refresh_dashboard()
        for w in walk(h):                                   # drawn widgets and hidden scrollbars take their card's colour
            if isinstance(w,(M.VoiceTrace,M.CommandLog)):
                p=w.master
                while not hasattr(p,"_bg_color"): p=p.master
                bg=C["card"] if self.in_card(w) else C["board"]; w.bg_color=bg; w.configure(bg=bg); w.redraw()
    def in_card(self,w):
        while w is not None and w is not self:
            if isinstance(w,ctk.CTkFrame) and w.cget("fg_color")==C["card"]: return True
            w=w.master
        return False
    def fix(self):
        for w in walk(self.page_host):
            if w.__class__.__name__=="CTkScrollbar" and getattr(w,"_fits",False): w.configure(button_color=C["card"] if self.in_card(w) else C["board"])
        if V=="4":
            self.session_name.configure(text_color="#FFFFFF"); self.session_note.configure(text_color="#C9C5BE"); self.session_clock.configure(text_color="#FFFFFF")
            for i,b in enumerate(self.session_buttons.winfo_children()): b.configure(fg_color=C["yellow"] if i==0 else "#3A3835",text_color="#FFFFFF",width=116)
def walk(w):
    yield w
    for c in w.winfo_children(): yield from walk(c)
for t in db.get_tasks(): db.delete_task(t["task_id"])
for t in ("Submit DBMS lab report","Revise neural networks, chapter 4","Collect 5 references for the thesis","Print the defense slides"): db.add_task(t)
db.toggle_task(db.get_tasks()[-1]["task_id"],True)
with db.db_session() as c: c.execute("delete from commands where raw_text like '%story%'")
import harness
E0=harness.Engine.execute_with_message
def ex(s,a,p):
    r=E0(s,a,{k:v for k,v in p.items() if k!="app"})
    if a=="start_timer": s.active_timer["remaining"]=1458
    return r
harness.Engine.execute_with_message=ex
a=make(lambda **k:Demo(**k)); pump(a,.8); a._toggle_listen(); pump(a,2.6); a._stop_listen(); pump(a,3.4); a.fix(); a.update()
out=S+f"/option_{V}.png"; shot(a,out)
from PIL import Image; i=Image.open(out); i.crop((8,0,i.width-8,i.height-8)).save(out); os._exit(0)
