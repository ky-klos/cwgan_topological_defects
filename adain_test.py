from utils import *

import torch

def get_mean_var_of_adainNew(adain_layer, embedding_layer):
    #create 10 dim one hot for 10 classes

    x = torch.arange(10)
    emb = embedding_layer(x)
    y_mean = adain_layer.shift(emb).view(10,-1,1,1)
    y_std = adain_layer.scale(emb).view(10,-1,1,1)
    return y_mean, y_std
    
def get_mean_var_of_adain(adain_layer, embedding_layer):
    #create 10 dim one hot for 10 classes

    x = torch.arange(10)##.cuda()
    emb = embedding_layer(x)
    y_ = adain_layer.label_emb(emb)
    y_ = y_.view(10, -1, 10)
    ch = y_.size()[1]
    y_std,y_mean = adain_layer.c_norm(y_,10,ch,eps=adain_layer.eps)
    return y_mean, y_std

checkpoint_path="./Generator_check_"
def plot_var_mean_adaIn(checkpoint_path, max_temp,channel,new_adain=False, plot_type='mean', meaned= False, epoch_max=130,epoch_step=5):
    import matplotlib.pyplot as plt
    all_means, all_vars = [], []
    for i in range(0,epoch_max,epoch_step):
        path = checkpoint_path + str(i)+".pth"
        model = torch.load(path, weights_only=False,map_location='cpu')
        if new_adain:
            mean, var = get_mean_var_of_adainNew(model.adain_norm[-1], model.label[0])
        else:
            mean, var = get_mean_var_of_adain(model.adain_norm[-1], model.label[0])
        all_means.append(mean)
        all_vars.append(var)


    all_means = torch.stack(all_means)
    all_vars = torch.stack(all_vars)
    all_means = all_means[:,:,:,0,0]
    all_vars = all_vars[:,:,:,0,0]
    
    corr_mean = torch.corrcoef(all_means[-1])
    corr_var = torch.corrcoef(all_vars[-1])
    fig, ax = plt.subplots(1, 2)

    ax_mean = ax[0].matshow(corr_mean.detach().cpu().numpy()[1:,1:],vmin=0, vmax=1)

    ax_var = ax[1].matshow(corr_var.detach().cpu().numpy()[1:,1:], vmin=0, vmax=1)
    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
    fig.colorbar(ax_var, cax=cbar_ax)
    plt.savefig("adain_check_{}_correlation.pdf".format(plot_type), dpi=300)
    plt.close()
    
    df_adain = pd.DataFrame.from_dict({'PCC_AdaIn_last_layer_mean': corr_mean.detach().cpu().numpy()[1:,1:].flatten(), 'PCC_AdaIn_last_layer_var': corr_var.detach().cpu().numpy()[1:,1:].flatten()})
    df_adain.to_csv('PCC_last_layer_AdaIn_SM_Fig.csv')


    for temp in range(1,max_temp):
        if plot_type == 'mean':
            if meaned:
                plt.plot(all_means.detach().cpu().numpy()[:,temp].mean(axis=1), label=f"temp {temp}")  
            else:
                plt.plot(all_means.detach().cpu().numpy()[:,temp,channel], label=f"temp {temp}")
             
        elif plot_type == 'var':
            if meaned:
                plt.plot(all_vars.detach().cpu().numpy()[:,temp].mean(axis=1), label=f"temp {temp}")
            else:
                plt.plot(all_vars.detach().cpu().numpy()[:,temp,channel], label=f"temp {temp}")
    plt.legend()
    plt.savefig("adain_check_{}_meaned_{}_channel_{}.pdf".format(plot_type, int(meaned), channel), dpi=300)
    plt.close()


for channel in range(1):
    plot_var_mean_adaIn(checkpoint_path=checkpoint_path, max_temp=10,channel=channel,new_adain=False, plot_type='mean', meaned= False)