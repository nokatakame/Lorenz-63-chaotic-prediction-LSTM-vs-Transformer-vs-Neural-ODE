import torch
import torch.nn as nn
from torchdiffeq import odeint , odeint_adjoint

class ODEFunc(nn.Module):
    def __init__(self,latent_dim=32):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(latent_dim,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,latent_dim))
        for layer in self.net:
            if isinstance(layer,nn.Linear):
                nn.init.normal_(layer.weight,mean=0,std=0.01)
                nn.init.zeros_(layer.bias)

    def forward(self,t,h):
        return self.net(h)

class Encoder(nn.Module):
    def __init__(self,input_dim=3,hidden_dim=64,latent_dim=32):
        super().__init__()
        self.lstm=nn.LSTM(input_size=input_dim,hidden_size=hidden_dim,num_layers=2,batch_first=True)
        self.fc=nn.Linear(hidden_dim,latent_dim)

    def forward(self,x):
        _,(h_n,_)=self.lstm(x)
        h_last=h_n[-1]
        return self.fc(h_last)

class Decoder(nn.Module):
    def __init__(self,latent_dim=32,output_dim=3):
        super().__init__()
        self.fc=nn.Linear(latent_dim,output_dim)

    def forward(self,h):
        return self.fc(h)

class NeuralODE(nn.Module):
    def __init__(self,input_dim=3,hidden_dim=64,latent_dim=32,output_dim=3,rtol=1e-3,atol=1e-4):
        super().__init__()
        self.encoder=Encoder(input_dim,hidden_dim,latent_dim)
        self.odefunc=ODEFunc(latent_dim)
        self.decoder=Decoder(latent_dim,output_dim)
        self.rtol=rtol
        self.atol=atol

    def forward(self,x,t_target):
        h0=self.encoder(x)
        h_traj=odeint_adjoint(self.odefunc,h0,t_target,method='dopri5',rtol=self.rtol,atol=self.atol)
        pred=self.decoder(h_traj)
        return pred

    def predict_one_step(self,x,dt=0.01):
        t=torch.tensor([0.0,dt],dtype=torch.float32)
        pred=self.forward(x,t)
        return pred[-1]

    def rollout(self ,x,steps,dt=0.01):
        preds=[]
        window=x.clone()
        self.eval()
        with torch.no_grad():
            for _ in range(steps):
                pred=self.predict_one_step(window,dt=dt)
                preds.append(pred.unsqueeze(1))
                window=torch.cat([window[:,1:,:],pred.unsqueeze(1)],dim=1)
        return torch.cat(preds,dim=1)

    def predict_irregular(self,x,t_points):
        t_tensor=torch.tensor([0.0]+t_points,dtype=torch.float32)
        pred=self.forward(x,t_tensor)
        return {t:pred[i+1] for i,t in enumerate(t_points)}

if __name__=="__main__":
    model=NeuralODE()
    dummy=torch.randn(4,50,3)
    out=model.predict_one_step(dummy)
    print("one-step output:",out.shape)

    rolled=model.rollout(dummy,steps=50)
    print("rollout output:",rolled.shape)

    irr=model.predict_irregular(dummy,[0.05,0.1,0.5,1.0,2.0])
    for t,v in irr.items():
        print(f"t={t}-->{v.shape}")

    total=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"total parametrs:{total:,}")



