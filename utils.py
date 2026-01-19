import torch
import torch.nn as nn
import kornia
from torch.nn.functional import pad

class UnetGenerator(nn.Module):
    def __init__(self, conv_after_upsample=None,gaussian_blur_params= [1,0.5],gaussian_blur= False,res = False, input_size=16, input_chan=1,embedding_dim=10, activation_function = 'leaky_Relu',activationfunction_parameter=0.01,num_downs=4, with_extra_down_depth = False, calc_depth=0, max_feature_map= 4, downsampling = 'avg' , noise_factor = 1.0,batchnorm=False, upsampling= 'conv_transposed'
                 ,numb_temp_labels = 10, norm_layer = 'instance', alpha = 0.5, AdaIn_start =0, extra_noise = True):##feature_map_list=[[1,1,2,2,2],[1,1,2,3,3]]
        super(UnetGenerator, self).__init__()
        self.num_downs = num_downs
        self.residual_block = nn.ModuleList()
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.adain_norm = nn.ModuleList()
        self.gaussian_blur = gaussian_blur
        self.gaussian_blur_params = gaussian_blur_params

        self.input_size = input_size

        self.noise_factor = noise_factor

        self.extra_noise = extra_noise

        self.nmb_temp_labels = numb_temp_labels
        
        self.embedding_dim = embedding_dim
        #ugly needs to be changed
        if max_feature_map == 1 :
            feature_map_list = [1,1,1,1,1]
        elif max_feature_map == 2:
            feature_map_list = [1,1,2,2,2]
        elif max_feature_map == 3:
            feature_map_list = [1,1,2,3,3]
        elif max_feature_map == 4:
            feature_map_list = [1,1,2,4,4]
        elif max_feature_map == 8:
            feature_map_list = [2,2,4,8,8]

        if activation_function == 'leaky_Relu':
            activationfunction = nn.LeakyReLU(negative_slope=activationfunction_parameter,inplace=True)
        elif activation_function == 'Relu':
            activationfunction = nn.ReLU(inplace=True)
        elif activation_function == 'PRelu':
            activationfunction = nn.PReLU(init=activationfunction_parameter)

        if norm_layer == None: #instance ; AdaIn
            self.use_normlayer = False
        else:
            self.use_normlayer = True

        self.AdaIn_start = AdaIn_start

        self.norm_layer = norm_layer

            






        if self.nmb_temp_labels > 0 :##warning here now nothing
            #print(self.nmb_temp_labels)
            self.label = nn.Sequential(nn.Embedding(self.nmb_temp_labels, self.embedding_dim),)#max_numb_labels_really,num_labels_xy
            ##nn.Linear(embedding_dim,1*self.input_size*self.input_size))
            ##input_chan += 1
            
            #self.label = None
            
        else:
            self.label = None

        for i in range(num_downs):

            res_list = [ResidualBlock(input_chan if i == 0 else 64*feature_map_list[i], 64*feature_map_list[i+1],res_block=res)]
                #[nn.Conv2d(input_chan if i == 0 else 64*feature_map_list[i], 64*feature_map_list[i+1], kernel_size=3, stride=1, padding=1, padding_mode ='circular'),
                #activationfunction,]
            if with_extra_down_depth:
                for j in range(calc_depth):
                    res_list.append(nn.Conv2d(64*feature_map_list[i+1], 64*feature_map_list[i+1], kernel_size=3, stride=1, padding=1, padding_mode ='circular'))
                    res_list.append(activationfunction)

            res_block = nn.Sequential(
                *res_list
            )
            self.residual_block.append(res_block)
            if downsampling == 'max':
                encoder_list = [nn.MaxPool2d(2,2)]
            elif downsampling == 'avg':
                encoder_list = [nn.AvgPool2d(2,2)]
            elif downsampling == 'sum':
                encoder_list = [SumPool2d(2,2)]
            elif downsampling == 'conv':
                encoder_list = [nn.Conv2d(64*feature_map_list[i+1],64*feature_map_list[i+1],kernel_size=3, stride=2, padding=1, padding_mode ='circular')]


            if batchnorm:
                encoder_list.append(nn.BatchNorm2d(64*feature_map_list[i+1]))

            encoder = nn.Sequential(
                *encoder_list
            )
            self.encoders.append(encoder)

            


        #if res:
        #
        #    add_res_blocks = {num_downs-1:1}
        
        adain_list = []
        for i in range(num_downs):
            
            if numb_temp_labels > 0 and i >  self.AdaIn_start and (self.norm_layer == 'instance' or self.norm_layer == None):
                
                ada = [AdaIN(in_channel=64*feature_map_list[num_downs-i], num_classes_emb=self.embedding_dim, alpha = alpha)]
                adain_list.append(ada[0])
                #adain= nn.Sequential(
                #*ada)
                #self.adain_norm.append(adain)
                

            if upsampling == 'conv_transposed':
                arr = [#CircularPad2d(), #now ith cricular padding
                    nn.ConvTranspose2d(64*feature_map_list[num_downs-i], 64*feature_map_list[num_downs-i-1], kernel_size=3, stride=2, padding=1, output_padding=1),]

                if self.use_normlayer:
                    if norm_layer == 'instance':
                        arr.append(nn.InstanceNorm2d(64*feature_map_list[num_downs-i-1]))
                    elif norm_layer == 'adaIn':
                        arr.append(AdaIN(in_channel=64*feature_map_list[num_downs-i-1], num_classes_emb=self.embedding_dim, alpha = alpha))
                arr.append(activationfunction)

            elif upsampling == 'bilinear_interpol':
                        
                arr = [
                    CircularUpscaleConv2d(64*feature_map_list[num_downs-i], 64*feature_map_list[num_downs-i-1],interpol_mode='bilinear'),
                    activationfunction,
                ]

            for j in range(calc_depth):
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1], kernel_size=3, stride=1, padding=1, padding_mode ='circular'))
                if self.use_normlayer:
                    if norm_layer == 'instance':
                        arr.append(nn.InstanceNorm2d(64*feature_map_list[num_downs-i-1]))
                    elif norm_layer == 'adaIn':
                        arr.append(AdaIN(in_channel=64*feature_map_list[num_downs-i-1], num_classes_emb=self.embedding_dim, alpha = alpha))
                arr.append(activationfunction)

            #if res and i in add_res_blocks:
            #    for q in range(3):
            #        arr.append(ResidualBlock(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1]))

            
            ##the follwing should be three of 5x5 convs for higher frequency spektrum 
            if conv_after_upsample == '3_5':
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1], kernel_size=5, stride=1, padding=2,padding_mode ='circular'))
                arr.append(activationfunction)
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1], kernel_size=5, stride=1, padding=2,padding_mode ='circular'))
                arr.append(activationfunction)
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 2 if i == num_downs - 1 else 64*feature_map_list[num_downs-i-1], kernel_size=5, stride=1, padding=2,padding_mode ='circular'))
                arr.append(nn.Tanh() if i == num_downs - 1 else activationfunction)
            elif conv_after_upsample == '3_3':
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1], kernel_size=3, stride=1, padding=1,padding_mode ='circular'))
                arr.append(activationfunction)
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1], kernel_size=3, stride=1, padding=1,padding_mode ='circular'))
                arr.append(activationfunction)
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 2 if i == num_downs - 1 else 64*feature_map_list[num_downs-i-1], kernel_size=3, stride=1, padding=1,padding_mode ='circular'))
                arr.append(nn.Tanh() if i == num_downs - 1 else activationfunction)
            elif conv_after_upsample == 'inception':
                arr.append(InceptionConv2d_mini(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1], padding_mode ='circular'))
                arr.append(activationfunction)
                arr.append(InceptionConv2d_mini(64*feature_map_list[num_downs-i-1], 64*feature_map_list[num_downs-i-1], padding_mode ='circular'))
                arr.append(activationfunction)
                arr.append(InceptionConv2d_mini(64*feature_map_list[num_downs-i-1], 2 if i == num_downs - 1 else 64*feature_map_list[num_downs-i-1], padding_mode ='circular'))
                arr.append(nn.Tanh() if i == num_downs - 1 else activationfunction)
            else:
                arr.append(nn.Conv2d(64*feature_map_list[num_downs-i-1], 2 if i == num_downs - 1 else 64*feature_map_list[num_downs-i-1], kernel_size=3, stride=1, padding=1,padding_mode ='circular'))
                arr.append(nn.Tanh() if i == num_downs - 1 else activationfunction)
            

            decoder = nn.Sequential(
                *arr
            )

            self.decoders.append(decoder)
        
        self.adain_list = adain_list
        self.adain_norm = nn.Sequential(*adain_list)

    def forward(self, x, labels=None):

        if self.label is not None:#self.nmb_temp_labels > 0:
            
            #print('True?')

            #input_image = input_image.view(-1,1,16,16)
            #input_image = input_image.float()
            #print(labels)

            labels_output = self.label(labels)
            #print(labels_output.size())
            ##labels_output = labels_output.view(-1,self.nmb_temp_labels,1,1)


        ##    x = torch.cat((x, labels_output.float()), dim=1)
            
        #else:
        #    print('not true')
        
        #print(torch.any(labels==2.))

        encodings = []
        for i in range(self.num_downs):
            #print(i, x.shape)
            x = self.residual_block[i](x)
            if self.gaussian_blur:

                x = kornia.filters.gaussian_blur2d(input=x,kernel_size=self.gaussian_blur_params[0],sigma=(self.gaussian_blur_params[1],self.gaussian_blur_params[1]),border_type='circular')#should only if batch size wrong

            x = self.encoders[i](x)
            encodings.append(x)

        #add some noise to x here
        ##noise = (torch.randn(x.shape, requires_grad= True)/self.noise_factor).to(x.device)
        x = x + (torch.randn(x.shape, requires_grad= True)/self.noise_factor).to(x.device)
        ##print('noise', noise)
        ##print('latent vector', x)
        

        for i in range(self.num_downs):
            #print(i, x.shape,labels.shape)
            if self.nmb_temp_labels > 0 and i >  self.AdaIn_start and (self.norm_layer == 'instance' or self.norm_layer == None):
                if self.extra_noise:
                    x = x+(torch.randn(x.shape, requires_grad= True)/10.).to(x.device)
                x = self.adain_norm[i-(self.AdaIn_start+1)](x,labels_output)
                #print(i,'check', x.shape,labels.shape)
            x = self.decoders[i](x)
            if i < self.num_downs - 1:
                #print(i,'check', x.shape,encodings[-i-2].shape)
                x = x + encodings[-i-2]  # skip connection
                
        ##hard constraint normalization
        
        ##x_norm = torch.norm(x, p=2, dim=1, keepdim=True) + 1e-12
        
        ##x= x/x_norm

        return x



    def test_input_output(self):
        input_tensor = torch.rand(1, 1, 16, 16)
        output_tensor = self.forward(input_tensor)
       
        assert input_tensor.shape[2:] == output_tensor.shape[2:], "Input and Output of UnetGenerator do not have the same shape"
        
    def change_noise_factor(self, new_noise_factor):
        self.noise_factor = new_noise_factor
    
class Critic(nn.Module):
    def __init__(self,max_feat=3,smaller_output_size = True,calc_depth =0,input_size=16,input_chan=3,norm_layer = 'None',with_extra_depth = True,
                 use_droput = 0,numb_temp_labels = 0,embedding_dim=100, activationfunction_parameter = 0.01,activation_function='leaky_Relu',res= True):
        super(Critic, self).__init__()

        self.input_size = input_size
        
        self.res= res
        if smaller_output_size:

            stride = 2

            self.output_size = 1##should not be hard coded
        else:

            stride = 1

            self.output_size = input_size
    
        self.nmb_temp_labels = numb_temp_labels

        self.critic_layers = nn.ModuleList()
        
        self.residual_layers = nn.ModuleList()
        
        ##self.fourier_trafo = nn.ModuleList()
        

        self.res = res

        if activation_function == 'leaky_Relu':
            activationfunction = nn.LeakyReLU(negative_slope=activationfunction_parameter,inplace=True)
        elif activation_function == 'Relu':
            activationfunction = nn.ReLU(inplace=True)
        elif activation_function == 'PRelu':
            activationfunction = nn.PReLU(init=activationfunction_parameter)

        if self.nmb_temp_labels > 0:

            self.label = nn.Sequential(nn.Embedding(numb_temp_labels, 1*self.input_size*self.input_size))#max_numb_labels_really,num_labels_xy
            ##nn.Linear(embedding_dim,1*self.input_size*self.input_size))
            input_chan += 1
        else:
            self.label = None

        self.nums_down = 4##should not be hard coded

        if max_feat == 2:

            feature_map_list = [1*64,1*64,2*64,2*64,2*64]

        elif max_feat == 3:


            feature_map_list = [1*64,1*64,2*64,3*64,3*64]#[64,64,128,128]##should not be hard coded
            
        elif max_feat == 4:


            feature_map_list = [1*64,1*64,2*64,4*64,4*64]#[64,64,128,128]##should not be hard coded
        elif max_feat == 8:


            feature_map_list = [2*64,2*64,4*64,8*64,8*64]#[64,64,128,128]##should not be hard coded
            
        
        ##fourier_channels = [self.input_size*self.input_size,2*self.input_size//2*self.input_size//2,2*self.input_size//4*self.input_size//4,2*self.input_size//8*self.input_size//8,2]

        

        if norm_layer == 'instance':
            self.norm = True
        else:
            self.norm = False

       

        for i in range(self.nums_down):

            critic_list = []
            
            ##fourier_list = []
            


            

            critic_list.append(InceptionConv2d(input_chan if i == 0 else feature_map_list[i], feature_map_list[i+1], kernel_size=3, stride=stride, padding=1, padding_mode ='circular'))
            
            if self.norm and i < self.nums_down-1:
                critic_list.append(nn.InstanceNorm2d(feature_map_list[i+1]))

            critic_list.append(activationfunction)
            
            if self.res:##Warning: not res and extra depth together !
                self.residual_layers.append(ResidualBlock(feature_map_list[i+1], feature_map_list[i+1],res_block=res,critic= True))
            if with_extra_depth:
                self.output_size = 1
                for j in range(calc_depth):
                    critic_list.append(nn.Conv2d(feature_map_list[i+1], feature_map_list[i+1], kernel_size=3, stride=1, padding=1, padding_mode ='circular'))
                    
                    if self.norm and i < self.nums_down-1:
                        critic_list.append(nn.InstanceNorm2d(feature_map_list[i+1]))
                    critic_list.append(activationfunction)
                    
            ##fourier_list.append(Fourier_trafo(input_chan*fourier_channels[i] if i == 0 else fourier_channels[i],fourier_channels[i+1]))

            critic_decoder = nn.Sequential(
                *critic_list
            )

            self.critic_layers.append(critic_decoder)
            
            ##fourier_trafo_list =  nn.Sequential(
            ##    *fourier_list
            ##)
            
            ##self.fourier_trafo.append(fourier_trafo_list)


            




        if use_droput > 0:

            self.dropout = nn.Dropout(use_droput)

            self.fc = nn.Sequential(self.dropout,nn.Linear(feature_map_list[-1]*self.output_size*self.output_size, 1))

        else:

            self.fc = nn.Linear(feature_map_list[-1]*self.output_size*self.output_size, 1) #+2 because of the concatnated fourier trafo part real + imag




    def forward(self, x, base_input, labels=None):
        
        ##print(self.fourier_trafo)
        
        ##fourier_x = torch.fft.fft2(x)
        ##fourier_x = torch.flatten(fourier_x, start_dim=1).view(x.size(0),1,-1)
        
        ##fourier_sep = torch.flatten(torch.cat((fourier_x.real, fourier_x.imag), dim=1), start_dim=1)
        
        
        
        ##for i in range(self.nums_down):
        
        ##    fourier_sep = self.fourier_trafo[i](fourier_sep)
            
        ##print(fourier_sep.shape)
        #print(fourier_sep[:,0].shape)
        
        #fourier_sep = torch.fft.ifft2(torch.complex(fourier_sep[:,0].view(-1,1),fourier_sep[:,1].view(-1,1)))
        
        ##print(fourier_sep)

        if self.nmb_temp_labels > 0:
            #input_image = input_image.view(-1,1,16,16)
            #input_image = input_image.float()

            labels_output = self.label(labels)
            labels_output = labels_output.view(-1,1,self.input_size,self.input_size)


            x = torch.cat((x, base_input,labels_output.float()), dim=1)

        else:
            x = torch.cat((x, base_input), dim=1)
            
        

        for i in range(self.nums_down):
            x = self.critic_layers[i](x)
            if self.res:
                x = self.residual_layers[i](x)

        #print(x.size())
        x = x.view(x.size(0), -1)
        
        #x = torch.cat((x,fourier_sep), dim=1 )
        
        
        x = self.fc(x)
        return x
    

    def gradient_penalty(self, real_data, fake_data, base_input, labels=None):
        device = real_data.device
        alpha = torch.rand(real_data.shape[0], 1, 1, 1).to(device)
        interpolates = (alpha * real_data + ((1 - alpha) * fake_data)).requires_grad_(True)
        d_interpolates = self.forward(interpolates, base_input,labels=labels)
        fake = torch.ones(real_data.shape[0], 1).to(device)
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.view(gradients.shape[0], -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        return gradient_penalty
   
class Critic_fourier(nn.Module):
    def __init__(self,label_projection=False,pre_decoding = False,pos_norm=False,log_type='log_10',spectral_norm=False,fouier_power_spectrum =False,fourier_in_forward= False,max_feat=3,
                 smaller_output_size = True,calc_depth =0,input_size=16,input_chan=2,norm_layer = 'None',with_extra_depth = True,
                 use_droput = 0,numb_temp_labels = 0,embedding_dim=100, activationfunction_parameter = 0.01,activation_function='leaky_Relu',res= True,batch=False):
        super(Critic_fourier, self).__init__()
        ## no instance norm ! when at all use spectral norm
        ##interpol in real space
        # might use log_e not log_10
        ##leaky relu 0.2 ??
        ##LR scheduler
        self.pre_decoding = pre_decoding
        self.fourier_in_forward = fourier_in_forward
        self.fourier_pwd_spec = fouier_power_spectrum
        self.log_type = log_type
        self.pos_norm = pos_norm
        self.input_size = input_size
        self.label_projection = label_projection
        
        self.res= res
        if smaller_output_size:

            stride = 2

            self.output_size = 1##should not be hard coded
        else:

            stride = 1

            self.output_size = input_size
    
        self.nmb_temp_labels = numb_temp_labels

        self.critic_layers = nn.ModuleList()
        
        self.residual_layers = nn.ModuleList()
        


        ##if batch:
        ##    input_chan += 2*2 #two from channels and two from batches
        if activation_function == 'leaky_Relu':
            activationfunction = nn.LeakyReLU(negative_slope=activationfunction_parameter,inplace=True)
        elif activation_function == 'Relu':
            activationfunction = nn.ReLU(inplace=True)
        elif activation_function == 'PRelu':
            activationfunction = nn.PReLU(init=activationfunction_parameter)


            
        if not fouier_power_spectrum:
            input_chan += 2




        

        if max_feat == 2:

            feature_map_list = [1*64,1*64,2*64,2*64,2*64]

        elif max_feat == 3:


            feature_map_list = [1*64,1*64,2*64,3*64,3*64]#[64,64,128,128]##should not be hard coded
            
        elif max_feat == 4:


            ##feature_map_list = [input_chan,64*16,64*16,64*8,64*8,64*4,64*4]#[64,64,128,128]##should not be hard coded
            feature_map_list = [1*64,1*64,2*64,4*64,4*64]#[input_chan*self.input_size*self.input_size,64*16,64*8,64*4,64*2,64*1]#[64,64,128,128]##should not be hard coded

        self.nums_down = int(len(feature_map_list))-1


        if norm_layer == 'instance':
            self.norm = True
        else:
            self.norm = False
            
        if self.pre_decoding:
            import copy
            
            input_pre = 2
            
            if not fouier_power_spectrum:
                input_pre += 2

            pre_spins_list = []
            
            
            if spectral_norm:
                pre_spins_list.append(nn.utils.spectral_norm(nn.Conv2d(input_pre,feature_map_list[0]//2, kernel_size=3, stride=1, padding=1, padding_mode ='zeros')))
                pre_spins_list.append(activationfunction)
                pre_spins_list.append(nn.utils.spectral_norm(nn.Conv2d(feature_map_list[0]//2,feature_map_list[0]//2, kernel_size=3, stride=1, padding=1, padding_mode ='zeros')))
                pre_spins_list.append(activationfunction)
            else:
                
                pre_spins_list.append(nn.Conv2d(input_pre,feature_map_list[0]//2, kernel_size=3, stride=1, padding=1, padding_mode ='zeros'))
                
                pre_spins_list.append(activationfunction)
                pre_spins_list.append(nn.Conv2d(feature_map_list[0]//2,feature_map_list[0]//2, kernel_size=3, stride=1, padding=1, padding_mode ='zeros'))
                
                pre_spins_list.append(activationfunction)

            self.pre_spins = nn.Sequential(*pre_spins_list)
            
            pre_defect_list = []
            
            pre_defect_list.append(nn.Conv2d(1,feature_map_list[0]//2, kernel_size=3, stride=1, padding=1, padding_mode ='circular'))   
            pre_defect_list.append(activationfunction)
            pre_defect_list.append(nn.Conv2d(feature_map_list[0]//2,feature_map_list[0]//2, kernel_size=3, stride=1, padding=1, padding_mode ='circular'))    
            pre_defect_list.append(activationfunction)
            
            self.pre_defects = nn.Sequential(*pre_defect_list)
            
            
            
            
            
            input_chan = feature_map_list[0]
        else:
            input_chan += 1 #this need original inpur channel to be two (now +1 because of the defect positions)
            
        if self.nmb_temp_labels > 0:

            self.label = nn.Sequential(nn.Embedding(numb_temp_labels, 1*self.input_size*self.input_size, max_norm=1))#max_numb_labels_really,num_labels_xy
            ##nn.Linear(embedding_dim,1*self.input_size*self.input_size))
            if not self.label_projection:
                input_chan += 1
        else:
            self.label = None
            
        self.input_cha = input_chan
        #critic_list.append(InceptionConv2d(input_chan if i == 0 else feature_map_list[i], feature_map_list[i+1], kernel_size=3, stride=stride, padding=1, padding_mode ='circular'))
        for i in range(self.nums_down):

            critic_list = []
            if i == 0:
                critic_list.append(nn.Conv2d(input_chan, feature_map_list[0], kernel_size=3, stride=1, padding=1, padding_mode = 'zeros'))
            
            ##fourier_list = []
            


            
            ##critic_list.append(InceptionConv2d(feature_map_list[i], feature_map_list[i+1], kernel_size=3, stride=1, padding=1, padding_mode = 'zeros' if fourier else 'circular' ))
            
            
            #critic_list.append(InceptionConv2d(input_chan if i == 0 else feature_map_list[i], feature_map_list[i+1], kernel_size=3, stride=1, padding=1, padding_mode ='circular'))
            #critic_list.append(nn.Conv2d(input_chan if i == 0 else feature_map_list[i], feature_map_list[i+1], kernel_size=3, stride=1, padding=1, padding_mode ='circular'))
            #critic_list.append(activationfunction)

            #average pool with stride 2

            if i < self.nums_down-1 and spectral_norm:

                critic_list.append(nn.utils.spectral_norm(nn.Conv2d(feature_map_list[i],feature_map_list[i+1], kernel_size=3, stride=2, padding=1, padding_mode ='zeros')))
            
            else:
                critic_list.append(nn.Conv2d(feature_map_list[i],feature_map_list[i+1], kernel_size=3, stride=2, padding=1, padding_mode ='zeros'))
            critic_list.append(activationfunction)
            
            if self.res and i<self.nums_down-1:##Warning: not res and extra depth together !
                self.residual_layers.append(ResidualBlock(feature_map_list[i+1], feature_map_list[i+1],res_block=res,critic= True, use_instancenorm=(self.norm and i < self.nums_down-1),fourier=True))


            critic_decoder = nn.Sequential(
                *critic_list
            )

            self.critic_layers.append(critic_decoder)
            


        if use_droput > 0:

            self.dropout = nn.Dropout(use_droput)

            self.fc = nn.Sequential(self.dropout,nn.Linear(feature_map_list[-1]*self.output_size*self.output_size, 1))

        else:

            self.fc = nn.Linear(feature_map_list[-1]*self.output_size*self.output_size, 1) #+2 because of the concatnated fourier trafo part real + imag



    def gradient_penalty(self, real_data, fake_data, base_input, labels=None):
        device = real_data.device
        alpha = torch.rand(real_data.shape[0], 1, 1, 1).to(device)
        interpolates = (alpha * real_data + ((1 - alpha) * fake_data)).requires_grad_(True)
        ##print('fak',fake_data.shape)
        ##print('real',real_data.shape)
        ##print('int',interpolates.shape)
        d_interpolates = self.forward(interpolates, base_input,labels=labels)
        
        ##print(d_interpolates)
        fake = torch.ones(real_data.shape[0], 1).to(device)
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.view(gradients.shape[0], -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        return gradient_penalty
   

    def forward(self, x, base_input, labels=None):
        
        ##should include fourier tranfsorm here so that the interpolation in gradient penalty can be done in real space 
        #spectral norm ?
        ##adding the projection of  embedding of temperature at the end makes sense ? 
        if self.fourier_in_forward:
            x = fourier_input(x,pos_norm = self.pos_norm,log=self.log_type,pwd_spect = self.fourier_pwd_spec )
            ##print('after_fourier',x.shape)
        ##print(self.input_cha)
        ## initial convs:
        
        if self.pre_decoding:
            
            x = self.pre_spins(x)
            y = self.pre_defects(base_input)
            
            x = torch.cat((x, y), dim=1)
            
        else:
            x = torch.cat((x, base_input), dim=1)
            
        
        if self.nmb_temp_labels > 0 and not self.label_projection:


            labels_output = self.label(labels)
            labels_output = labels_output.view(-1,1,self.input_size,self.input_size)


            x = torch.cat((x, labels_output.float()), dim=1)

        ##else:
        ##    x = torch.cat((x, base_input), dim=1)
        
        ##x = torch.flatten(x, start_dim = 1, end_dim=-1) #flatten
        ##print(x.shape)
        

        for i in range(self.nums_down):
            x = self.critic_layers[i](x)
            ##print(i,x.shape)

        #print(x.size())
        x = x.view(x.size(0), -1)
        
        
        x = self.fc(x)#should be size (-1,1)
        if self.label_projection and self.nmb_temp_labels > 0:
            
            labels_output = self.label(labels).reshape(-1,self.input_size*self.input_size)
            projection = (x * labels_output).sum(dim=1, keepdim=True)
            x = x+projection
            
        return x    #should be size (-1,1) or better (-1) right ?
       
class CircularPad2d(nn.Module):
    def __init__(self, padding=(1,1,1,1)):
        super(CircularPad2d, self).__init__()
        self.padding = padding

    def forward(self,input):
        return pad(input=input,mode='circular',pad=self.padding)

    def __repr__(self):
        return self.__class__.__name__ + str(self.padding)

class CircularUpscaleConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, interpol_mode = 'bilinear'):
        super(CircularUpscaleConv2d, self).__init__()
        
        self.upscale = nn.Upsample(scale_factor=2, mode=interpol_mode)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1,padding_mode='circular') 

    def forward(self, x):
        x = pad(x, (1,1,1,1), mode='circular')
        x = self.upscale(x)
        x = x[:, :, 2:-2, 2:-2]
        x = self.conv(x)
        return x
        
class InceptionConv2d(nn.Module):
    """
    Drop-in replacement for nn.Conv2d that uses an Inception-like architecture with
    parallel convolution paths that are concatenated.
    
    Parameters match the standard Conv2d:
    - in_channels: Number of input channels
    - out_channels: Number of output channels
    - kernel_size: Size of the convolution kernel
    - stride: Stride of the convolution
    - padding: Padding added to the input
    - padding_mode: The padding mode ('zeros', 'reflect', 'replicate', or 'circular')
    - bias: If True, adds a learnable bias to the output
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, 
                 padding_mode='circular', bias=True):
        super(InceptionConv2d, self).__init__()
        
        # Handle kernel size provided as a single number
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
            
        # Ensure out_channels is divisible by 4 for the parallel paths
        path1_channels = out_channels // 4
        path2_channels = out_channels // 4
        path3_channels = out_channels // 4
        path4_channels = out_channels - path1_channels - path2_channels - path3_channels
        
        # Path 1: 1x1 convolution with stride
        self.path1 = nn.Conv2d(in_channels, path1_channels, kernel_size=1, 
                              stride=stride, bias=bias)
        
        # Path 2: 1x1 followed by kernel_size convolution
        self.path2_1x1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, 
                                  stride=1, bias=bias)
        self.path2 = nn.Conv2d(in_channels // 2, path2_channels, kernel_size=kernel_size, 
                              stride=stride, padding=padding, padding_mode=padding_mode, bias=bias)
        
        # Path 3: 1x1 followed by 3x3 followed by kernel_size convolution
        self.path3_1x1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, 
                                  stride=1, bias=bias)
        self.path3_3x3 = nn.Conv2d(in_channels // 2, in_channels // 2, kernel_size=5, 
                                  stride=1, padding=2, padding_mode=padding_mode, bias=bias)
        self.path3 = nn.Conv2d(in_channels // 2, path3_channels, kernel_size=kernel_size, 
                              stride=stride, padding=padding, padding_mode=padding_mode, bias=bias)
        
        # Path 4: Pooling/conv with stride followed by 1x1 convolution
        self.pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=padding)#avgpool
        self.path4 = nn.Conv2d(in_channels, path4_channels, kernel_size=1, 
                              stride=1, bias=bias)
            
    def forward(self, x):
        path1_output = self.path1(x)
        
        path2_output = self.path2_1x1(x)
        path2_output = self.path2(path2_output)
        
        path3_output = self.path3_1x1(x)
        path3_output = self.path3_3x3(path3_output)
        path3_output = self.path3(path3_output)
        
        path4_output = self.pool(x)
        path4_output = self.path4(path4_output)
        
        # Concatenate across the channel dimension
        output = torch.cat([path1_output, path2_output, path3_output,path4_output], dim=1)
            
        return output        

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, res_block= True, group_num = 32, use_groupnorm = False, use_instancenorm = False, critic= False):
        super().__init__()

        self.use_groupnorm = use_groupnorm
        self.use_instance = use_instancenorm
        self.activation = nn.LeakyReLU(negative_slope=0.01,inplace=True)
        self.use_res_block = res_block

        block = []
        

        if self.use_res_block:

            block = []
            
            if in_channels == out_channels:
                self.residual_layer = nn.Identity()
            else:
                self.residual_layer = nn.Conv2d(in_channels, out_channels,kernel_size=1, padding=0, bias= False)
            
            if critic: #should be here anyways the same size ?
                block.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,stride=1, padding_mode='circular'))
                block.append(self.activation)
                block.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1,padding_mode='circular'))
                block.append(self.activation)
                block.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1,padding_mode='circular'))
                #block.append(self.activation)

                
            else:

                if self.use_groupnorm:
                    block.append(nn.GroupNorm(group_num, in_channels))
                    block.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1,padding=1, padding_mode='circular'))
                    block.append(self.activation)
                    block.append(nn.GroupNorm(group_num, in_channels))
                    block.append(self.activation)
                    block.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1,padding=1, padding_mode='circular'))
                    
                else:
                    block.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1,padding_mode='circular'))
                    block.append(self.activation)
                    block.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,stride=1, padding_mode='circular'))
                    block.append(self.activation)
                    block.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1,padding_mode='circular'))
                    #block.append(self.activation)


    


        else:

            block = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode ='circular'),
                self.activation,]
            
        self.block = nn.Sequential(*block)



        #self.groupnorm_1 = nn.GroupNorm(group_num, in_channels)
        #self.conv_1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode='circular')

        #self.groupnorm_2 = nn.GroupNorm(group_num, out_channels)
        #self.conv_2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode='circular')

        #self.conv_3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode='circular')


    def forward(self, x):

        #print(self.use_groupnorm)
        residue = x
        x = self.block(x)

        if self.use_res_block:

            #print('check')

            x = self.activation(x + self.residual_layer(residue))

        #if self.use_groupnorm:
        #    x = self.groupnorm_1(x)
        #x = self.conv_1(x)
        #x = self.activation(x)
        #if self.use_groupnorm:
        #    x = self.groupnorm_2(x)
        #x = self.activation(x)
        #x = self.conv_2(x)

        return x 

class AdaIN(nn.Module):
    def __init__(self, in_channel, num_classes_emb, eps=1e-5, alpha = 0.5):
        super().__init__()
        self.num_classes = num_classes_emb
        self.eps = eps
        self.alpha = alpha
        ##self.l1 = nn.Linear(num_classes, in_channel*4, bias=True) #bias is good :)# should be embedded no ? Why 4 ?
        ##self.emb = nn.Embedding(num_classes, num_classes)

        ##self.emb = nn.Embedding(num_classes, num_classes)

        ##self.l1 = nn.Linear(num_classes, in_channel*4, bias=True)

        self.label_emb = nn.Linear(num_classes_emb, in_channel*num_classes_emb)# maybe larger embedinng dim ? 100 ?
            #nn.Linear(100,in_channel,bias=True))#should be same number of channel as x
       

    def c_norm(self, x, bs, ch, eps=1e-7):
        ##assert isinstance(x, torch.cuda.FloatTensor)
        x_var = x.var(dim=-1, correction=0) + eps
        x_std = x_var.sqrt().view(bs, ch, 1, 1)
        x_mean = x.mean(dim=-1).view(bs, ch, 1, 1)
        return x_std, x_mean

    def forward(self, x, y):
        #print('check?')
        #print(x.size(0)==y.size(0))
        assert x.size(0)==y.size(0)
        size = x.size()
        bs, ch = size[:2]
        #print(x.size())

        #print(self.label_emb(y).size())
        
        x_ = x.view(bs, ch, -1)
        y_ = self.label_emb(y).view(bs, ch, -1)
        x_std, x_mean = self.c_norm(x_, bs, ch, eps=self.eps)
        y_std, y_mean = self.c_norm(y_, bs, ch, eps=self.eps)
        #print('var data',x_std)
        #print('var label',y_std)
        out =   ((x - x_mean.expand(size)) / x_std.expand(size)) \
                * y_std.expand(size) + y_mean.expand(size)

        out = self.alpha*out +(1-self.alpha)*x #extra regularizer espcially if extra noise included , also because of shortcuts


        return out

class SumPool2d(nn.Module):
    """
    A 2D sum pooling layer.
    
    The layer takes an input of shape (N, C, H, W) and returns an output of shape (N, C, H_out, W_out),
    where H_out and W_out are calculated based on the kernel size, stride, and padding.
    
    :param kernel_size: The size of the window to take a sum over. Can be a single integer or a tuple (kH, kW).
    :param stride: The stride of the window. Can be a single integer or a tuple (sH, sW).
    :param padding: Implicit zero padding to be added on both sides. Can be a single integer or a tuple (pH, pW).
    :param ceil_mode: When True, will use ceil instead of floor to compute the output shape.
    """
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False):
        super(SumPool2d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.ceil_mode = ceil_mode
        
        # Ensure kernel_size, stride, and padding are tuples for consistency
        if isinstance(self.kernel_size, int):
            self.kernel_size = (self.kernel_size, self.kernel_size)
        if isinstance(self.stride, int):
            self.stride = (self.stride, self.stride)
        if isinstance(self.padding, int):
            self.padding = (self.padding, self.padding)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Use unfold to extract sliding windows from the input tensor
        # input shape: (N, C, H, W)
        unfolded = input.unfold(2, self.kernel_size[0], self.stride[0]).unfold(3, self.kernel_size[1], self.stride[1])
        # unfolded shape: (N, C, (H_out), (W_out), kernelH, kernelW)
        
        # Sum over the kernel dimensions
        #maybe einops better her just to make sure the right dimensional are summed
        summed = unfolded.contiguous().view(unfolded.size(0), unfolded.size(1), -1, self.kernel_size[0] * self.kernel_size[1]).sum(-1)
        # summed shape: (N, C, H_out * W_out)
        
        # Reshape to (N, C, H_out, W_out)
        output = summed.view(input.size(0), input.size(1), unfolded.size(2), unfolded.size(3))
        
        return output    

class InceptionConv2d_mini(nn.Module):

    def __init__(self, in_channels, out_channels, 
                 padding_mode='circular', bias=True):
        super(InceptionConv2d_mini, self).__init__()
        
        # Ensure out_channels is divisible by 4 for the parallel paths
        path1_channels = out_channels // 2
        path2_channels = out_channels // 2

        
        # Path 1:  3 times 3x3 convolution with stride
        self.path11 = nn.Conv2d(in_channels, path1_channels, kernel_size=3, 
                              stride=1, padding=1,bias=bias,padding_mode=padding_mode)

        # Path 2: 3 times 5 x5 convoltuion
        self.path21 = nn.Conv2d(in_channels, path2_channels, kernel_size=5, 
                              stride=1, padding=2,padding_mode=padding_mode,bias=bias)

            
    def forward(self, x):
        path1_output = self.path11(x)
        path2_output = self.path21(x)
        
        # Concatenate across the channel dimension
        output = torch.cat([path1_output, path2_output], dim=1)
            
        return output
    
class AddGaussianNoise(object):#Need extra decay of noice
    def __init__(self, mean=0., std=1.,epoch=1.,device='cpu'):
        self.std = std
        self.mean = mean
        self.epoch = epoch
        self.device = device


    def __call__(self, tensor):
        return torch.add(tensor,(torch.mul(torch.div((torch.randn(tensor.size(),device=self.device)*self.std + self.mean),self.epoch),0.2)))

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)
    
def fourier_input(input_tensor,log=False):
    input_tensor = torch.fft.fft2(input_tensor)
    input_tensor = torch.fft.fftshift(input_tensor)
    input_tensor = torch.abs(input_tensor)**2
    if log == 'log_10':
        input_tensor = torch.log10(input_tensor +1.)
    elif log == 'log_e': #should make no difference but does?
        input_tensor = torch.log(input_tensor +1.)
    else:
        raise ValueError('No Log?')
    input_tensor = 2*(input_tensor/torch.max(input_tensor)-0.5)
    
    ##take log(1+x) of this 
    
    ##print(torch.max(input_tensor), torch.min(input_tensor))
    
    return input_tensor
