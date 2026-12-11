"""run_benchmark.py end to end, with the robots' eyes replaced by run D's saved answers."""
import sys,os,json,re,glob; A=sys.argv[1]; sys.path.insert(0,A); os.chdir(A)
import run_benchmark as rb, path_finder as pf
pf.CONTEXT_MATCHING=True; pf.SCENE_WEIGHTING=False
B=json.load(open("case_boxes.json")); LOG={}; cur=[None]
for p in glob.glob("bench_logs_nbhd_context_only/**/case_*.txt",recursive=True): LOG[os.path.basename(p)[:-4]]=open(p).read()
class P:
    def __init__(s,n,photo,t): s.k=n[6:]
    crops={}
    def detect(s,extra_prompts=()):
        d=re.findall(r'"([^"]*)"',re.search(rf"robot_{s.k} -> path_finder observation_report\s+(.*)",LOG[cur[0]])[1]); out=[]
        for o,x in zip(B[s.k],d):
            pre,_,post=x.partition(" made of "); col=pre[:-len(o["label"])].strip()
            out.append({**o,"description":x,"attributes":{"color":col or None,"material":post or None}})
        return out
    def answer(s,ids,q):
        for m in re.findall(rf"robot_{s.k} -> path_finder clarification_answer\s+picked=(\S+) \(([\d.]+)\)",LOG[cur[0]]):
            if m[0] in ids: return m[0],"",float(m[1])
        return None,"none",0.0
rb.get_perceiver=lambda n,p,t:P(n,p,t)
old=rb.run_case
def rc(c): cur[0]=c["case_id"]; return old(c)
rb.run_case=rc; sys.argv=["x"]; 
out=os.environ["OUT"]; os.makedirs(out,exist_ok=True); rb.LOG_DIR=out+"/logs"; rb.RESULTS_FILE=out+"/replay.json"
rb.main()
