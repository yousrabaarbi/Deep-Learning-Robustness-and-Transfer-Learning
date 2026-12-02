"""Frozen benchmark encoders; shared MTCNN square crops. No identity lookup output."""
from pathlib import Path
import zipfile, numpy as np, cv2, torch
from PIL import Image
from .data import download


def normalize(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def crop(img,box):
    h,w=img.shape[:2]
    if box is None or not np.all(np.isfinite(box)):
        side=min(w,h)*.65; cx=w/2;cy=h/2
    else:
        x1,y1,x2,y2=box; side=max(x2-x1,y2-y1,2);cx=(x1+x2)/2;cy=(y1+y2)/2
    # Affine extraction with reflected borders, maintaining a square.
    m=np.float32([[160/side,0,80-cx*160/side],[0,160/side,80-cy*160/side]])
    return cv2.warpAffine(img,m,(160,160),borderMode=cv2.BORDER_REFLECT_101)

class Models:
    def __init__(self,root):
        from facenet_pytorch import MTCNN, InceptionResnetV1
        import onnxruntime as ort
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.det=MTCNN(keep_all=True,device=self.device,thresholds=[.6,.7,.7],min_face_size=20)
        self.fn=InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        model_dir=Path(root)/'data/raw/models';model_dir.mkdir(parents=True,exist_ok=True)
        path=model_dir/'w600k_r50.onnx'
        if not path.exists():
            archive=download('https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip',model_dir/'buffalo_l.zip')
            with zipfile.ZipFile(archive) as z:
                matches=[n for n in z.namelist() if n.endswith('/w600k_r50.onnx') or n=='w600k_r50.onnx'];assert len(matches)==1
                with z.open(matches[0]) as f,path.open('wb') as out:
                    import shutil;shutil.copyfileobj(f,out)
        if hasattr(ort,'preload_dlls'):
            try: ort.preload_dlls()
            except Exception: pass
        providers=['CUDAExecutionProvider','CPUExecutionProvider'] if self.device=='cuda' and 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
        self.arc=ort.InferenceSession(str(path),providers=providers)
        print('Torch:',self.device,'ArcFace:',self.arc.get_providers())
        if self.device!='cuda' or self.arc.get_providers()[0]!='CUDAExecutionProvider': print('WARNING: CPU inference may be slow. Check Colab GPU/CUDA runtime.')

    def detect(self,imgs):
        boxes,probs,lms=self.det.detect([Image.fromarray(a) for a in imgs],landmarks=True)
        result=[]
        for b,p,l in zip(boxes,probs,lms):
            if b is None or len(b)==0: result.append((np.full(4,np.nan),np.full((5,2),np.nan))); continue
            b = np.asarray(b, dtype=np.float32)
            l = np.asarray(l, dtype=np.float32)
            i = np.argmax((b[:,2]-b[:,0])*(b[:,3]-b[:,1]))
            result.append((b[i], l[i]))
        return result

    @torch.inference_mode()
    def encode(self,crops):
        x=np.stack(crops); t=torch.from_numpy(x.copy()).permute(0,3,1,2).float().to(self.device)
        f=self.fn((t-127.5)/128.).cpu().numpy()
        # Official w600k_r50 uses RGB, (x-127.5)/127.5, 112x112.
        a=np.stack([cv2.resize(i,(112,112)) for i in x]).transpose(0,3,1,2).astype(np.float32)
        a=(a-127.5)/127.5
        inp=self.arc.get_inputs()[0]; batch=inp.shape[0]
        if batch==1: out=np.concatenate([self.arc.run(None,{inp.name:r[None]})[0] for r in a])
        else: out=self.arc.run(None,{inp.name:a})[0]
        assert f.shape[1]==out.shape[1]==512
        return normalize(f),normalize(out)
