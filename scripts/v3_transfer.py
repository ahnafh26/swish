"""Fine-tune the final R(2+1)D block on source-rate clips, one game split at a time."""
import copy
import torch
from torch import nn
from v2_features import net
from v3_compare import dataset
from v3_dense import evaluate


def features(x, m):
    bottom = nn.Sequential(m.stem,m.layer1,m.layer2,m.layer3,m.layer4[0]).cuda().eval()
    batches = []
    with torch.no_grad(), torch.autocast("cuda"):
        for i in range(0,len(x),6):
            a = torch.from_numpy(x[i:i+6]).cuda().float()[:,None]/255
            a = nn.functional.interpolate(a, size=(17,112,112), mode="trilinear", align_corners=False)
            a = (a.expand(-1,3,-1,-1,-1)-.45)/.225
            batches.append(bottom(a).half().cpu())
    return torch.cat(batches).numpy()


def main():
    keep, x = dataset()
    m, _ = net("r2p1")
    z = features(x,m)
    del x

    def build():
        return nn.Sequential(copy.deepcopy(m.layer4[1]), nn.AdaptiveAvgPool3d(1),
                             nn.Flatten(), nn.Linear(512,1)).cuda()

    evaluate(keep,z,"transfer60",build,epochs=3,lr=.0001,features=True)


if __name__ == "__main__":
    main()
