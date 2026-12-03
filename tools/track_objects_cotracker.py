"""Run official CoTracker3 on the existing object's and background's seeds."""
from pathlib import Path
import argparse,os,sys,json,time
os.environ['CUDA_VISIBLE_DEVICES']=''
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ego_bridge.paths import models_dir,third_party_dir


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--seeds',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    start=time.time();torch.set_num_threads(4);cv2.setNumThreads(2)
    seed=np.load(a.seeds,allow_pickle=False)
    groups=[]
    for name in ['object_tracks','background_tracks']:
        pts=seed[name][0]
        if len(pts)>128:pts=pts[np.linspace(0,len(pts)-1,128,dtype=int)]
        groups.append(pts)
    points=np.concatenate(groups);queries=torch.tensor(np.c_[np.zeros(len(points)),points],dtype=torch.float32)[None]
    cap=cv2.VideoCapture(str(a.video));frames=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        frames.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
    cap.release();video=torch.from_numpy(np.array(frames)).permute(0,3,1,2)[None].float()
    path=models_dir()/'object_frontend/cotracker3/scaled_offline.pth'
    if not path.exists():raise FileNotFoundError(f'Missing CoTracker3 weights: {path}')
    sys.path.insert(0,str(third_party_dir()/'co-tracker'))
    from cotracker.predictor import CoTrackerPredictor
    model=CoTrackerPredictor(checkpoint=str(path),offline=True,v2=False).eval()
    with torch.inference_mode():tracks,visible=model(video,queries=queries)
    tracks=tracks[0].numpy();visible=visible[0].numpy();n=len(groups[0])
    np.savez_compressed(a.output,object_tracks=tracks[:,:n],object_visibility=visible[:,:n],
        background_tracks=tracks[:,n:],background_visibility=visible[:,n:],timestamps_s=seed['timestamps_s'])
    report={'model':'CoTracker3 scaled_offline','device':'cpu','seconds':time.time()-start,
        'frames':len(frames),'object_points':n,'background_points':len(groups[1]),
        'object_visible_per_frame':visible[:,:n].sum(1).tolist(),
        'background_visible_per_frame':visible[:,n:].sum(1).tolist()}
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
