"""Create figures and submission drafts; final metrics are read from completed runs only."""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .degrade import CONDITIONS,POSE,label

PILOT=[('Clean',.989,.94,1),('Blur σ=3',.985,.83,1),('Blur σ=5',.882,.39,.99),('Resolution 1/4',.986,.94,1),('Resolution 1/8',.949,.51,.995),('JPEG Q10',.992,.93,1),('Shadow 0.9',.999,.95,1),('Gamma 4',.967,.88,.99),('Occlusion 20%',.987,.84,.93),('Occlusion 40%',.965,.74,.815)]
REFS=[
('Cao2018','Q. Cao, L. Shen, W. Xie, O. M. Parkhi, and A. Zisserman, “VGGFace2: A dataset for recognising faces across pose and age,” Proc. IEEE FG, 2018, pp. 67–74.','https://doi.org/10.1109/FG.2018.00020'),
('Deng2019','J. Deng, J. Guo, N. Xue, and S. Zafeiriou, “ArcFace: Additive angular margin loss for deep face recognition,” Proc. IEEE/CVF CVPR, 2019, pp. 4690–4699.','https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html'),
('Esler','T. Esler, “facenet-pytorch,” software repository.','https://github.com/timesler/facenet-pytorch'),
('Huang2007','G. B. Huang, M. Ramesh, T. Berg, and E. Learned-Miller, “Labeled Faces in the Wild: A database for studying face recognition in unconstrained environments,” Univ. Massachusetts Amherst, Tech. Rep. 07-49, 2007.','https://vis-www.cs.umass.edu/lfw/'),
('InsightFace','InsightFace, “Model zoo: buffalo_l,” software and pretrained model documentation.','https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md'),
('Sandberg','D. Sandberg, “facenet: Face recognition using TensorFlow,” software repository.','https://github.com/davidsandberg/facenet'),
('Schroff2015','F. Schroff, D. Kalenichenko, and J. Philbin, “FaceNet: A unified embedding for face recognition and clustering,” Proc. IEEE CVPR, 2015, pp. 815–823.','https://openaccess.thecvf.com/content_cvpr_2015/html/Schroff_FaceNet_A_Unified_2015_CVPR_paper.html'),
('Scikit','scikit-learn developers, “LFW dataset loader,” source and Figshare checksums.','https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py'),
('Szegedy2017','C. Szegedy, S. Ioffe, V. Vanhoucke, and A. A. Alemi, “Inception-v4, Inception-ResNet and the impact of residual connections on learning,” Proc. AAAI, 2017, pp. 4278–4284.','https://arxiv.org/abs/1602.07261'),
('Zhang2016','K. Zhang, Z. Zhang, Z. Li, and Y. Qiao, “Joint face detection and alignment using multitask cascaded convolutional networks,” IEEE Signal Process. Lett., vol. 23, no. 10, pp. 1499–1503, 2016.','https://doi.org/10.1109/LSP.2016.2603342')]


def collect(root):
    root=Path(root);r=root/'results';p=r/'exp03_model_comparison/all_conditions.csv';diff=r/'exp03_model_comparison/paired_rank1_differences.csv';ab=r/'exp04_detector_ablation';pose=r/'exp05_pose'
    if not p.exists() or not diff.exists():return None
    a=pd.read_csv(p); expected={label(k,v) for k,v in CONDITIONS}
    if len(a)!=52 or set(a.condition)!=expected or not (a.n_pairs==6000).all() or not (a.n_gallery==1680).all():return None
    if len(pd.read_csv(diff))!=26:return None
    if len(list(ab.glob('*__summary.csv')))!=13 or len(list(pose.glob('*__summary.csv')))!=3 or not (pose/'natural_pose_proxy.csv').exists():return None
    return a,pd.read_csv(diff),pd.concat([pd.read_csv(x) for x in sorted(ab.glob('*__summary.csv'))]),pd.concat([pd.read_csv(x) for x in sorted(pose.glob('*__summary.csv'))]),pd.read_csv(pose/'natural_pose_proxy.csv')

def make_figures(root,data):
    root=Path(root);d=root/'documentation/figures';d.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180})
    pilot=pd.DataFrame(PILOT,columns=['condition','auc','rank1','detection']);pilot.to_csv(root/'results/exp00_reported_pilot.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.6,3.8));x=np.arange(len(pilot));ax.bar(x-.19,pilot.rank1,.38,label='Rank-1');ax.bar(x+.19,pilot.auc,.38,label='ROC-AUC');ax.plot(x,pilot.detection,'o--',label='Face found',color='#475569',lw=1);ax.set_xticks(x,pilot.condition,rotation=40,ha='right');ax.set_ylim(0,1.08);ax.set_ylabel('Proportion');ax.legend(loc='lower left',ncol=3,fontsize=8);ax.set_title('Reported pilot: 200 pairs / 100 identities');fig.tight_layout();fig.savefig(d/'pilot.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.5,2.4));
    if data is None:
        ss=pilot.iloc[[0,2,4,5,9]];ax.barh(np.arange(len(ss)),ss.rank1);ax.set_yticks(np.arange(len(ss)),ss.condition);ax.invert_yaxis()
    else:
        aa=data[0];tags=['clean','blur_5','resolution_0.125','jpeg_10','occlusion_0.4'];yy=np.arange(len(tags))
        for offset,(m,g) in zip([-.18,.18],aa.groupby('model')):
            ax.barh(yy+offset,g.set_index('condition').loc[tags].rank1,.34,label=m)
        ax.set_yticks(yy,['Clean','Blur 5','Resolution 1/8','JPEG 10','Occlusion 40%']);ax.invert_yaxis();ax.legend(fontsize=6,loc='lower right')
    ax.set_xlim(0,1.02);ax.set_xlabel('Rank-1');fig.tight_layout();fig.savefig(d/'paper_rank1.png');plt.close(fig)
    if data is None:return d
    a,diff,ab,pose,nat=data
    # Multiple panels show complete severity sweeps, including baseline.
    fig,axes=plt.subplots(2,3,figsize=(9,5),sharey=True);families=['blur','resolution','jpeg','shadow','darkening','occlusion']
    for ax,f in zip(axes.flat,families):
        tags=['clean']+[label(k,v) for k,v in CONDITIONS if k==f]; x=np.arange(len(tags))
        for model,g in a.groupby('model'):
            g=g.set_index('condition').loc[tags];ax.plot(x,g.rank1,'o-',label=model)
        ax.set_xticks(x,['clean']+[t.split('_')[1] for t in tags[1:]],rotation=35,ha='right');ax.set_title(f.replace('_',' ').title());ax.grid(axis='y',alpha=.2);ax.set_ylim(0,1.04)
    axes[0,0].set_ylabel('Rank-1');axes[1,0].set_ylabel('Rank-1');handles,labs=axes[0,0].get_legend_handles_labels();fig.legend(handles,labs,loc='upper center',ncol=2);fig.tight_layout(rect=(0,0,1,.93));fig.savefig(d/'rank1_sweeps.png');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(9,5),sharey=True)
    for ax,f in zip(axes.flat,families):
        tags=['clean']+[label(k,v) for k,v in CONDITIONS if k==f];x=np.arange(len(tags))
        for model,g in a.groupby('model'):
            g=g.set_index('condition').loc[tags];ax.plot(x,g.fixed_clean_far001_tar,'o-',label=model)
        ax.set_xticks(x,['clean']+[t.split('_')[1] for t in tags[1:]],rotation=35,ha='right');ax.set_title(f.title());ax.grid(axis='y',alpha=.2);ax.set_ylim(0,1.04)
    axes[0,0].set_ylabel('TAR (clean threshold)');axes[1,0].set_ylabel('TAR (clean threshold)');h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2);fig.tight_layout(rect=(0,0,1,.93));fig.savefig(d/'tar_sweeps.png');plt.close(fig)
    tags=['blur_5','resolution_0.125','jpeg_10','shadow_0.9','darkening_4','occlusion_0.4'];g=diff.set_index('condition').loc[tags];fig,ax=plt.subplots(figsize=(7.8,3.7));x=np.arange(len(g));v=g.arc_minus_facenet.to_numpy()*100;lo=g.ci95_low.to_numpy()*100;hi=g.ci95_high.to_numpy()*100;ax.errorbar(x,v,yerr=[np.maximum(v-lo,0),np.maximum(hi-v,0)],fmt='o',capsize=4);ax.axhline(0,color='gray');ax.set_xticks(x,tags,rotation=30,ha='right');ax.set_ylabel('ArcFace − FaceNet (pp)');ax.set_title('Paired rank-1 differences (95% bootstrap intervals)');fig.tight_layout();fig.savefig(d/'paired.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,3.6));x=np.arange(len(tags));sub=ab[(ab.model=='FaceNet-style')].set_index(['mode','condition']);fallback=a[a.model=='FaceNet-style'].set_index('condition');ax.bar(x-.25,fallback.loc[tags].rank1,.25,label='Fallback');ax.bar(x,sub.reindex([('strict',t) for t in tags]).rank1,.25,label='Strict');ax.bar(x+.25,sub.reindex([('oracle',t) for t in tags]).rank1,.25,label='Clean-box diagnostic');ax.set_xticks(x,tags,rotation=30,ha='right');ax.set_ylim(0,1.05);ax.set_ylabel('Rank-1');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(d/'ablation.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.2));
    for model,g in pose.groupby('model'):
        g=g.sort_values('level');base=a[(a.model==model)&(a.condition=='clean')].rank1.iloc[0];ax.plot([0]+g.level.tolist(),[base]+g.rank1.tolist(),'o-',label=model)
    ax.set(xlabel='Absolute in-plane rotation (degrees)',ylabel='Rank-1',ylim=(0,1.04));ax.legend();fig.tight_layout();fig.savefig(d/'pose.png');plt.close(fig)
    return d
