import torch
import torch.nn as nn

class lorenzLSTM(nn.Module):
    def __init__(self, input_dim=3,hidden_dim=128,num_layers=2,output_dim=3):
        super(lorenzLSTM,self).__init__()
        self.hidden_dim=hidden_dim
        self.num_layers = num_layers

        self.lstm=nn.LSTM(input_size=input_dim,hidden_size=hidden_dim,num_layers=num_layers,batch_first=True,dropout=0.1)
        self.fc=nn.Linear(hidden_dim,output_dim)

    def forward(self,x):
        lstm_out,_=self.lstm(x)
        last_hidden=lstm_out[:,-1,:]
        out=self.fc(last_hidden)
        return out 

    def rollout(self,x,steps):
        preds=[]
        window=x.clone()

        self.eval()
        with torch.no_grad():
            for _ in range(steps):
                pred=self.forward(window)
                preds.append(pred.unsqueeze(1))
                window = torch.cat([window[:,1:,:],pred.unsqueeze(1)],dim=1)
        return torch.cat(preds,dim=1)

if __name__ == "__main__":
    model=LorenzLSTM()
    dummy=torch.randn(32,50,3)
    out=model(dummy)
    print("one-step output shape:",out.shape)
    rolled=model.rollout(dummy,steps=500)
    print("Rollout output shape:",rolled.shape)