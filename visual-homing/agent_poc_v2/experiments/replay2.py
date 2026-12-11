import sys,os; A=sys.argv[1]; photo=sys.argv[2]=="1"
src=open("/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2/experiments/replay.py").read().replace('s.k=n[6:]','s.k=n[6:]; s.image_path=photo_')
src=src.replace("def __init__(s,n,photo,t)","def __init__(s,n,photo_,t)").replace("pf.CONTEXT_MATCHING=True;","pf.CONTEXT_MATCHING=True; pf.PHOTO_LINKS=(sys.argv[2]=='1') if len(sys.argv)>2 else False;")
exec(src)
