"""Explain the frozen patch using one corrected practice example, not test data."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    root=Path(__file__).resolve().parent
    folder=root/'artifacts/manual-editor'
    practice=torch.load(folder/'practice.pt',weights_only=True)
    before=torch.load(folder/'diagnostics/baseline.pt',weights_only=True)
    after=torch.load(folder/'diagnostics/sandal-openings.pt',weights_only=True)
    index=1176
    fig,axes=plt.subplots(1,4,figsize=(12,3.2),layout='constrained')
    axes[0].imshow(practice['x'][index,0],cmap='gray',vmin=0,vmax=1)
    axes[0].set_title('Practice sandal\nOriginally called a sneaker')
    axes[1].imshow(before['conv1'][index,3],cmap='magma',vmin=0)
    axes[1].set_title('Existing first-layer feature\nResponds to dark gaps')
    axes[2].imshow(after['conv2'][index,0],cmap='magma',vmin=0)
    axes[2].set_title('Hand-written new feature\nEnclosed dark regions')
    for ax in axes[:3]:ax.set_xticks([]);ax.set_yticks([])
    classes=[5,7]
    x=np.arange(2)
    axes[3].bar(x-.17,before['logits'][index,classes],width=.34,color='#64748b',label='Before')
    axes[3].bar(x+.17,after['logits'][index,classes],width=.34,color='#2563eb',label='Manual patch')
    axes[3].set_xticks(x,['Sandal','Sneaker']);axes[3].set_ylabel('Classifier score (logit)')
    axes[3].set_title('Targeted score change\nNow classified as a sandal')
    axes[3].legend(frameon=False,fontsize=8)
    fig.suptitle('A reasoning-led patch: program a hole detector into an inactive CNN channel',fontsize=13)
    fig.text(.5,-.06,'Illustrative practice example chosen because the patch corrected it. Aggregate test gain: +0.08 percentage points; separate holdout: no gain.',ha='center',fontsize=9)
    fig.savefig(root/'results/manual-edit-example.png',dpi=180,bbox_inches='tight')
    fig.savefig(root/'results/manual-edit-example.svg',bbox_inches='tight')


if __name__=='__main__':
    main()
