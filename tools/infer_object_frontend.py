"""CPU-only first-frame object mask, metric-depth estimate and semantic angles.

Official weights are read from $EGO_MODELS_DIR/object_frontend and upstream code
from $EGO_THIRD_PARTY_DIR (Depth-Anything-V2, Orient-Anything-V2).
No robot labels, object meshes, human pose ground truth or future labels used.
"""
from pathlib import Path
import argparse, gc, hashlib, json, os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ego_bridge.paths import models_dir, third_party_dir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--object-text', required=True, help='Grounding DINO text prompt, e.g. "red mug."')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    identity={'video_sha256':hashlib.sha256(a.video.read_bytes()).hexdigest(),'object_text':a.object_text}
    identity_path=a.output/'input_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError('Output folder belongs to another input/query; use a fresh output directory')
    identity_path.write_text(json.dumps(identity,indent=2))
    status = {'started_unix':time.time(), 'device':'cpu', 'object_text':a.object_text}
    def stage(value, **kwargs):
        status.update(stage=value, updated_unix=time.time(), **kwargs)
        (a.output/'inference_status.json').write_text(json.dumps(status, indent=2))
        print(json.dumps(status), flush=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(a.video))
    ok, frame = cap.read(); cap.release()
    if not ok: raise ValueError('Cannot read RGB input')
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    modelroot = models_dir()/'object_frontend'
    if not (a.output/'mask.png').exists():
        stage('detecting_object')
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamProcessor, SamModel
        folder = modelroot/'grounding-dino-tiny'
        proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(folder, local_files_only=True).eval()
        inp = proc(images=image, text=a.object_text, return_tensors='pt')
        with torch.inference_mode(): pred = model(**inp)
        result = proc.post_process_grounded_object_detection(pred, inp.input_ids,
            box_threshold=.25, text_threshold=.25, target_sizes=[image.size[::-1]])[0]
        if len(result['boxes']) == 0: raise ValueError('Object detector found no matching object')
        best = int(torch.argmax(result['scores']))
        box = result['boxes'][best].tolist()
        receipt = {'query':a.object_text, 'box_xyxy':box,
            'score':float(result['scores'][best]), 'label':result['labels'][best]}
        (a.output/'detection.json').write_text(json.dumps(receipt, indent=2))
        del model, proc, pred, inp; gc.collect()
        stage('segmenting_object', detection=receipt)
        proc = SamProcessor.from_pretrained(modelroot/'sam-vit-base', local_files_only=True)
        model = SamModel.from_pretrained(modelroot/'sam-vit-base', local_files_only=True).eval()
        inp = proc(images=image, input_boxes=[[box]], return_tensors='pt')
        with torch.inference_mode(): pred = model(**inp)
        masks = proc.image_processor.post_process_masks(pred.pred_masks,
            inp['original_sizes'], inp['reshaped_input_sizes'])[0][0]
        selected = int(pred.iou_scores[0,0].argmax())
        mask = masks[selected].numpy().astype(np.uint8)
        if mask.sum() < 100: raise ValueError('Object mask too small')
        cv2.imwrite(str(a.output/'mask.png'), mask*255)
        receipt['sam_predicted_iou'] = float(pred.iou_scores[0,0,selected])
        (a.output/'detection.json').write_text(json.dumps(receipt, indent=2))
        del model, proc, pred, inp; gc.collect()
    mask = cv2.imread(str(a.output/'mask.png'), 0) > 0
    if not (a.output/'depth.npy').exists():
        stage('estimating_depth')
        sys.path.insert(0, str(third_party_dir()/'Depth-Anything-V2/metric_depth'))
        from depth_anything_v2.dpt import DepthAnythingV2
        model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48,96,192,384], max_depth=20)
        model.load_state_dict(torch.load(modelroot/'Depth-Anything-V2-Metric-Hypersim-Small/depth_anything_v2_metric_hypersim_vits.pth', map_location='cpu', weights_only=True))
        model.eval()
        with torch.inference_mode(): depth = model.infer_image(frame)
        np.save(a.output/'depth.npy', depth)
        del model; gc.collect()
    if not (a.output/'mask_refined.json').exists():
        stage('refining_foreground_depth_layer')
        depth=np.load(a.output/'depth.npy')
        yy,xx=np.nonzero(mask)
        values=np.log(np.maximum(depth[mask],1e-6)).astype(np.float32)
        cv2.setRNGSeed(20261007)
        _,labels,centers=cv2.kmeans(values[:,None],2,None,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,.001),3,cv2.KMEANS_PP_CENTERS)
        near=int(np.argmin(centers));candidate=np.zeros_like(mask)
        candidate[yy[labels[:,0]==near],xx[labels[:,0]==near]]=True
        n,lab,stat,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
        candidate=lab==(1+np.argmax(stat[1:,cv2.CC_STAT_AREA]))
        cy,cx=np.nonzero(candidate)
        foreground_fraction=float(candidate.sum()/mask.sum())
        # Only refine when two substantial, separated depth layers were found.
        if .2<foreground_fraction<.85 and abs(float(centers[0,0]-centers[1,0]))>.15:
            from transformers import SamProcessor, SamModel
            proc=SamProcessor.from_pretrained(modelroot/'sam-vit-base',local_files_only=True)
            model=SamModel.from_pretrained(modelroot/'sam-vit-base',local_files_only=True).eval()
            near_dist=cv2.distanceTransform(candidate.astype(np.uint8),cv2.DIST_L2,5)
            far_dist=cv2.distanceTransform((mask&~candidate).astype(np.uint8),cv2.DIST_L2,5)
            py,px=np.unravel_index(near_dist.argmax(),near_dist.shape)
            ny,nx=np.unravel_index(far_dist.argmax(),far_dist.shape)
            box=[int(cx.min()),int(cy.min()),int(cx.max()),int(cy.max())]
            inp=proc(images=image,input_boxes=[[box]],input_points=[[[[px,py],[nx,ny]]]],
                input_labels=[[[1,0]]],return_tensors='pt')
            with torch.inference_mode():pred=model(**inp)
            masks=proc.image_processor.post_process_masks(pred.pred_masks,inp['original_sizes'],inp['reshaped_input_sizes'])[0][0]
            candidates=masks.numpy().astype(bool)
            # Prefer agreement with the depth foreground rather than larger masks.
            scores=[float((m&candidate).sum()/max(1,(m|candidate).sum())) for m in candidates]
            selected=int(np.argmax(scores));refined=candidates[selected]
            cv2.imwrite(str(a.output/'mask_initial.png'),mask.astype(np.uint8)*255)
            mask=refined
            cv2.imwrite(str(a.output/'mask.png'),mask.astype(np.uint8)*255)
            del model,proc,pred,inp;gc.collect()
            report={'refined':True,'foreground_fraction':foreground_fraction,
                'prompts':'automatically derived from initial mask and depth layers; no hand-clicked labels',
                'positive_xy':[int(px),int(py)],'negative_xy':[int(nx),int(ny)],
                'depth_foreground_iou':scores[selected]}
        else:report={'refined':False,'foreground_fraction':foreground_fraction}
        (a.output/'mask_refined.json').write_text(json.dumps(report,indent=2))
    if not (a.output/'orientation.json').exists():
        checkpoint = modelroot/'OriAnyV2_ckpt/demo_ckpts/rotmod_realrotaug_best.pt'
        if not checkpoint.exists(): raise FileNotFoundError(f'Missing Orient Anything V2 weights: {checkpoint}')
        stage('estimating_orientation')
        sys.path.insert(0, str(third_party_dir()/'Orient-Anything-V2'))
        from vision_tower import VGGT_OriAny_Ref
        from vggt.utils.load_fn import load_and_preprocess_images
        # Use official alpha removal result (our SAM mask), padded to 85% occupancy.
        yy, xx = np.nonzero(mask)
        rgb = np.asarray(image).copy(); rgb[~mask] = 255
        crop = Image.fromarray(rgb).crop((int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)))
        edge = int(max(crop.size)/.85)
        padded = Image.new('RGB', (edge,edge), 'white')
        padded.paste(crop, ((edge-crop.width)//2, (edge-crop.height)//2))
        padded.save(a.output/'orientation_input.png')
        model = VGGT_OriAny_Ref(out_dim=900, dtype=torch.float32, nopretrain=True)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.eval()
        inputs = load_and_preprocess_images([str(a.output/'orientation_input.png')], mode='pad')[None]
        with torch.inference_mode(): logits = model(inputs).reshape(-1,900)[0]
        angles = [int(logits[:360].argmax()), int(logits[360:540].argmax())-90, int(logits[540:].argmax())-180]
        np.save(a.output/'orientation_logits.npy', logits.numpy())
        receipt = {'model':'Orient Anything V2', 'azimuth_elevation_roll_deg':angles,
            'rotation_convention':'native model angles; camera basis must be specified explicitly by the adapter',
            'device':'cpu', 'official_weights':True, 'input_mask':'SAM',
            'semantic_axes_accuracy_verified':False}
        (a.output/'orientation.json').write_text(json.dumps(receipt, indent=2))
    stage('completed', elapsed_s=time.time()-status['started_unix'])


if __name__ == '__main__': main()
