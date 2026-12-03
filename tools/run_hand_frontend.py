"""Official pretrained hand-network inference (HaWoR, or WiLoR) on one RGB video.

Writes ``predictions.npz`` (camera-space OpenPose21 joints per hand, validity,
detector boxes/scores, intrinsics, timestamps) and ``receipt.json`` into the
output directory. Run it in the upstream HaWoR/WiLoR environment; MANO files
must be obtained under the MANO license.

Expected layout of --models (default: $EGO_MODELS_DIR/hand_frontends):

    WiLoR/pretrained_models/{detector.pt, wilor_final.ckpt, model_config.yaml}
    WiLoR/mano_data/{mano/, mano_mean_params.npz}
    HaWoR/hawor/{checkpoints/hawor.ckpt, model_config.yaml}
"""
from pathlib import Path
import argparse,os,sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ego_bridge.paths import models_dir,third_party_dir

UPSTREAM={'wilor':'WiLoR','hawor':'HaWoR'}


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('method',choices=['wilor','hawor'])
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--intrinsics',type=Path,help='Optional 3x3 camera matrix (.npy) at video resolution')
    parser.add_argument('--models',type=Path,default=models_dir()/'hand_frontends',
                        help='Hand-network weights (default: $EGO_MODELS_DIR/hand_frontends)')
    parser.add_argument('--repo',type=Path,help='Upstream source checkout (default: $EGO_THIRD_PARTY_DIR/HaWoR or WiLoR)')
    parser.add_argument('--device',default=None,help='Torch device (default: cuda if available, else cpu)')
    args=parser.parse_args()
    video=args.video.resolve();output_dir=args.output_dir.resolve();models=args.models.resolve()
    intrinsics=args.intrinsics.resolve() if args.intrinsics else None
    repo=(args.repo or third_party_dir()/UPSTREAM[args.method]).resolve()
    checkpoint=models/({'wilor':'WiLoR/pretrained_models/wilor_final.ckpt','hawor':'HaWoR/hawor/checkpoints/hawor.ckpt'}[args.method])
    if not checkpoint.exists():raise FileNotFoundError(f'Missing official weights: {checkpoint}')
    os.environ.update(TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',PYOPENGL_PLATFORM='glx',NO_ALBUMENTATIONS_UPDATE='1')
    import numpy as np,cv2,torch,inspect
    device=args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    # Compatibility for licensed upstream MANO pickles using older NumPy/chumpy.
    for k,v in {'bool':bool,'int':int,'float':float,'complex':complex,'object':object,'str':str,'unicode':str}.items():
        if k not in np.__dict__:setattr(np,k,v)
    if not hasattr(inspect,'getargspec'):inspect.getargspec=inspect.getfullargspec
    torch.set_num_threads(8);torch.manual_seed(0)
    method=args.method
    sys.path.insert(0,str(repo));os.chdir(repo)
    output_dir.mkdir(parents=True,exist_ok=True)
    state={'method':method,'stage':'loading','device':device,'started_unix':time.time(),'input_modalities':['RGB'],'gt_hand_labels_used':False,'manually_fitted_offsets':False}
    status=output_dir/'status.json'
    def save():status.write_text(json.dumps(state,indent=2))
    save()
    from ultralytics import YOLO
    detector=YOLO(str(models/'WiLoR/pretrained_models/detector.pt'))
    if method=='wilor':
        from wilor.configs import get_config
        from wilor.models import WiLoR
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.utils import recursive_to
        from wilor.utils.renderer import cam_crop_to_full
        cfg=get_config(str(models/'WiLoR/pretrained_models/model_config.yaml'),update_cachedir=False)
        cfg.defrost();cfg.MODEL.BBOX_SHAPE=[192,256];cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS',None)
        cfg.MANO.MODEL_PATH=str(models/'WiLoR/mano_data/mano');cfg.MANO.DATA_DIR=str(models/'WiLoR/mano_data');cfg.MANO.MEAN_PARAMS=str(models/'WiLoR/mano_data/mano_mean_params.npz');cfg.freeze()
        model=WiLoR(cfg,init_renderer=False)
    else:
        from hawor.configs import get_config
        from lib.models.hawor import HAWOR
        cfg=get_config(str(models/'HaWoR/hawor/model_config.yaml'),update_cachedir=False)
        cfg.defrost();cfg.MODEL.BBOX_SHAPE=[192,256];cfg.MODEL.BACKBONE.TORCH_COMPILE=0
        cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS=None
        cfg.MANO.MODEL_PATH=str(models/'WiLoR/mano_data/mano');cfg.MANO.DATA_DIR=str(models/'WiLoR/mano_data');cfg.MANO.MEAN_PARAMS=str(models/'WiLoR/mano_data/mano_mean_params.npz');cfg.freeze()
        model=HAWOR(cfg)
    content=torch.load(checkpoint,map_location='cpu',weights_only=False)
    weights=content.get('state_dict',content)
    mismatch=model.load_state_dict(weights,strict=False)
    state['load_missing_keys']=list(mismatch.missing_keys);state['load_unexpected_keys']=list(mismatch.unexpected_keys)
    missing_parameters=set(mismatch.missing_keys)&set(dict(model.named_parameters()))
    assert not missing_parameters,missing_parameters
    del content,weights
    model=model.to(device).eval()
    name=video.stem;folder=output_dir
    state['stage']='inference';save()
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        frames.append(f)
    cap.release()
    if len(frames)<2 or fps<=0:raise ValueError('Video must have at least two readable frames and a positive frame rate')
    h,w=frames[0].shape[:2]
    if intrinsics:
        k=np.load(intrinsics,allow_pickle=False)
        if k.shape!=(3,3) or not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0:raise ValueError('Expected finite 3x3 intrinsics at video resolution')
        calibration='provided intrinsic matrix at video resolution'
    else:
        k=np.array([[1.1*max(h,w),0,(w-1)/2],[0,1.1*max(h,w),(h-1)/2],[0,0,1.]])
        calibration='approximate focal = 1.1 * image size; not calibrated'
    all_joints=np.full((len(frames),2,21,3),np.nan,np.float32)
    valid=np.zeros((len(frames),2),bool);boxes=np.full((len(frames),2,4),np.nan,np.float32);scores=np.zeros((len(frames),2),np.float32)
    started=time.monotonic()
    for i,frame in enumerate(frames):
        pred=detector(frame,conf=.3,device=device,verbose=False)[0]
        for det in pred.boxes:
            side=int(det.cls.item());conf=float(det.conf.item())
            if side not in (0,1) or conf<=scores[i,side]:continue
            boxes[i,side]=det.xyxy[0].detach().cpu().numpy();scores[i,side]=conf
    if method=='wilor':
        for i,frame in enumerate(frames):
            sides=np.where(scores[i]>.0)[0]
            if not len(sides):continue
            ds=ViTDetDataset(cfg,frame,boxes[i,sides],sides,rescale_factor=2.0,fp16=False)
            for batch in torch.utils.data.DataLoader(ds,batch_size=1,num_workers=0):
                batch=recursive_to(batch,device)
                with torch.inference_mode():out=model(batch)
                camera=out['pred_cam'].clone();camera[:,1]*=2*batch['right']-1
                trans=cam_crop_to_full(camera,batch['box_center'].float(),batch['box_size'].float(),batch['img_size'].float(),float(k[0,0]))
                for j in range(len(trans)):
                    side=int(batch['right'][j].item());p=out['pred_keypoints_3d'][j].detach().cpu().numpy().copy();p[:,0]*=2*side-1
                    all_joints[i,side]=p+trans[j].detach().cpu().numpy();valid[i,side]=True
            print(json.dumps({'method':method,'clip':name,'frame':i+1,'total':len(frames)}),flush=True)
    else:
        images=folder/'frames';images.mkdir(exist_ok=True)
        paths=[]
        for i,frame in enumerate(frames):
            p=images/f'{i:06d}.png';cv2.imwrite(str(p),frame);paths.append(str(p))
        for side in (0,1):
            found=np.where(scores[:,side]>0)[0]
            if len(found)<2:continue
            indices=np.arange(found[0],found[-1]+1)
            bb=np.stack([np.interp(indices,found,boxes[found,side,d]) for d in range(4)],axis=-1)
            with torch.inference_mode():
                result=model.inference(np.array(paths)[indices],bb,img_focal=float(k[0,0]),img_center=[w/2,h/2],device=device,do_flip=side==0)
                output=model.mano(global_orient=result['pred_rotmat'][:,[0]].to(device),hand_pose=result['pred_rotmat'][:,1:].to(device),betas=result['pred_shape'].to(device),pose2rot=False)
                joints=output.joints.detach().cpu().numpy();joints[:,:,0]*=2*side-1
                joints+=result['pred_trans'].numpy()
            all_joints[indices,side]=joints;valid[indices,side]=True
            print(json.dumps({'method':method,'clip':name,'side':side,'frames':len(indices)}),flush=True)
    elapsed=time.monotonic()-started
    np.savez_compressed(folder/'predictions.npz',joints_camera=all_joints,valid=valid,detector_scores=scores,boxes=boxes,intrinsics=k,timestamps_s=np.arange(len(frames))/fps)
    record={'clip':name,'method':method,'frames':len(frames),'fps':fps,'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),'input_video':str(video),'intrinsics_source':calibration,'device':device,'seconds_detection_and_inference':elapsed,'valid_hand_frames':valid.sum(axis=0).tolist(),'joint_order':'OpenPose21 (thumb 0-1-2-3-4, index 0-5-6-7-8)','output_frame':'camera; no world-space SLAM applied','detector':'official WiLoR YOLO weights (also used by HaWoR)','temporal_model':method=='hawor','posthoc_pixel_alignment':False}
    (folder/'receipt.json').write_text(json.dumps(record,indent=2))
    state.update(stage='completed',finished_unix=time.time(),receipt=record);save()


if __name__=='__main__':main()
