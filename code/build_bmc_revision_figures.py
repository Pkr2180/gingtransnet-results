"""Update source-generated diagrams for the single-study manuscript revision."""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import build_bmc_manuscript as b

root=Path(__file__).resolve().parent
backup=root/'manuscript_bmc/revision_backup/figures'
backup.mkdir(parents=True,exist_ok=True)
for name in ['N3_study_design.png','S3_label_provenance.png']:
    if not (backup/name).exists(): shutil.copy2(root/'study_figures'/name,backup/name)

fig,ax=plt.subplots(figsize=(12,6.6))
ax.set(xlim=(0,100),ylim=(0,100)); ax.axis('off')

def box(x,y,w,h,title,lines,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1',
                              facecolor=color,edgecolor='#65768a',linewidth=1))
    ax.text(x+2,y+h-4,title,ha='left',va='top',fontsize=10,fontweight='bold',color='#142c44')
    ax.text(x+2,y+h-11,'\n'.join(lines),ha='left',va='top',fontsize=9,linespacing=1.6,color='#293c50')

def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,
                                linewidth=1.4,color='#526c86'))

ax.text(0,98,'One retrospective study: internal training and external validation',
        fontsize=14,fontweight='bold',va='top',color='#142c44')
box(1,61,43,29,'Internal development: corpora A and B',[
    f'{b.T("AB_n")} whole images; folder-derived G0–G2',
    'Grouped five-fold cross-validation',
    'Separate fitting, selection, calibration and test partitions'], '#eef4fa')
box(55,61,43,29,'Whole-image model for external testing',[
    'Checkpoint-saving refit on A/B only',
    f'Average probabilities from {b.T("ext_models")} fold models',
    'No corpus H images used to fit or select these models'], '#eef4fa')
arrow(44.5,76,54,76)
box(1,22,43,29,'Examiner-graded corpus H',[
    f'{b.T("H_images_labelled")} labelled images; {b.T("H_teeth")} teeth',
    'Three periodontists; tooth-level MGI 0–4',
    f'Overlap screen: {b.T("gate_pixel_dup")} confirmed duplicates / {b.T("gate_n_external")} images'], '#edf7f1')
box(55,22,43,29,'External validation: whole images in H',[
    'Reference: maximum tooth MGI per image',
    'MGI 1–2 versus MGI 3–4; inflammation detection',
    'Only predictions from A/B-trained refit models'], '#fff4e8')
arrow(76,60.5,76,52)
arrow(44.5,36,54,36)
ax.text(1,12,'Secondary internal analysis within H',fontsize=10,fontweight='bold',color='#226147')
ax.text(1,6,'A separate tooth-level model uses grouped cross-validation and matched ablations on MGI labels.\n'
        'These tooth-level results are internal validation; no external tooth-level test set was available.',
        fontsize=9,va='top',linespacing=1.5,color='#293c50')
fig.tight_layout()
fig.savefig(root/'study_figures/N3_study_design.png',dpi=300,bbox_inches='tight',facecolor='white')
plt.close(fig)

# Correct the five-grade label explanation in the source-generated annotation figure.
import build_study_figures as sf
source=(root/'build_study_figures.py').read_text(encoding='utf-8')
source=source.replace('MGI runs 0-4, so teeth span 6 classes','Classes 2–6 encode five MGI grades')
source=source.replace('tooth class = c-2\\n(adopted)','MGI = c-2\\n(initial classes 2–5)')
namespace={'__name__':'revision_figure_module','__file__':str(root/'build_study_figures.py')}
exec(compile(source,str(root/'build_study_figures.py'),'exec'),namespace)
namespace['fig_label_provenance']()
print('Revised study-design and label-decoding figures.')
