"""Read the province from the left edge independently of the following letters."""
import torch
from torch import nn
from lpr.ccpd import PROVINCES


class ProvinceNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        prev = 1
        for width,stride in [(32,1),(32,2),(64,1),(64,2),(96,1),(128,2),(160,1)]:
            layers.extend([nn.Conv2d(prev,width,3,stride,1,bias=False),
                           nn.BatchNorm2d(width),nn.SiLU()])
            prev = width
        self.net = nn.Sequential(*layers,nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),
                                 nn.Dropout(.2),nn.Linear(640,len(PROVINCES)))

    def forward(self,x):
        x = x[:,:,:,:28]
        var,mean = torch.var_mean(x,(2,3),correction=0,keepdim=True)
        return self.net((x-mean)*torch.rsqrt(var+.001))


def load_province(folder, device):
    path = folder/"province.pt"
    if not path.is_file():
        return None
    net = ProvinceNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def refine(net, batch, probabilities):
    """Conservatively revise only uncertain province predictions."""
    if net is None or float(probabilities[0].max()) >= .985:
        return probabilities
    alt = net(batch[:1]).softmax(1)[0]
    if float(alt.max()) > .80:
        probabilities[0,:len(PROVINCES)] = .35*probabilities[0,:len(PROVINCES)] + .65*alt
    return probabilities
