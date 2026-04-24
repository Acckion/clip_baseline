#  ------------------------------------------------------------------------------------------
#  This code is reconstructed based on loralib (https://github.com/microsoft/LoRA) by Baijiong Lin.
#  ------------------------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from typing import Optional, List
import numpy as np

def set_param(curr_mod, name, param=None, mode='update'):
    r"""Refer to https://github.com/Baijiong-Lin/MOML/blob/main/MTL/utils.py"""
    if '.' in name:
        n = name.split('.')
        module_name = n[0]
        rest = '.'.join(n[1:])
        for name, mod in curr_mod.named_children():
            if module_name == name:
                return set_param(mod, rest, param, mode=mode)
    else:
        if mode == 'update':
            delattr(curr_mod, name)
            setattr(curr_mod, name, param)
        elif mode == 'get':
            if hasattr(curr_mod, name):
                p = getattr(curr_mod, name)
                return p

class LoRALayer():
    def __init__(
        self, 
        r: int, 
        lora_alpha: int, 
        fan_in_fan_out: bool = False,
        dropout_rate:float = 0,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        self.dropout_rate = dropout_rate
        if self.r > 0:
            #self.scaling = self.lora_alpha / self.r
            self.scaling = self.lora_alpha/math.sqrt(self.r) # 
        # Mark the weight as unmerged
        self.merged = False
        # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        self.fan_in_fan_out = fan_in_fan_out
        # define params that require LoRA {'param_name': 'lora_name'}
        self.params_with_lora = {}

    def register_lora_param(self):
        r"""Register LoRA matrix"""
        for param_name, lora_name in self.params_with_lora.items():
            assert len(eval(f'self.{param_name}').size()) == 2
            self.register_parameter(f'{lora_name}_lora_A', 
                nn.Parameter(eval(f'self.{param_name}').new_zeros((self.r, eval(f'self.{param_name}').size()[1])))
                )
            self.register_parameter(f'{lora_name}_lora_B', 
                nn.Parameter(eval(f'self.{param_name}').new_zeros((eval(f'self.{param_name}').size()[0], self.r)))
                )
                
            eval(f'self.{param_name}').requires_grad = False

    def init_lora_param(self):
        for param_name, lora_name in self.params_with_lora.items():
            if hasattr(self, f'{lora_name}_lora_A'):
                # initialize A the same way as the default for nn.Linear and B to zero
                nn.init.kaiming_uniform_(eval(f'self.{lora_name}_lora_A'), a=math.sqrt(5))
                nn.init.zeros_(eval(f'self.{lora_name}_lora_B'))

    def transpose(self, w: torch.Tensor):
        return w.transpose(0, 1) if self.fan_in_fan_out else w

    def merge_BA(self, param_name: str):
        lora_name = self.params_with_lora[param_name]
        return self.transpose((eval(f'self.{lora_name}_lora_B') @ eval(f'self.{lora_name}_lora_A')).view(eval(f'self.{param_name}').shape))

    
   
    
    def merge_lora_param(self):
        r"""p_new = p + scaling * B @ A and keep differentiable to A and B"""
        for param_name, lora_name in self.params_with_lora.items():
            p = set_param(self, param_name, mode='get')
            # detach() is very important here
            
            p_new = p.detach() + self.merge_BA(param_name) * self.scaling
            set_param(self, param_name, param=p_new, mode='update')

    def add_lora_data(self):
        r"""NOT differentiable"""
        for param_name, lora_name in self.params_with_lora.items():
            eval(f'self.{param_name}').data += self.merge_BA(param_name) * self.scaling
    
    def sub_lora_data(self):
        r"""NOT differentiable"""
        for param_name, lora_name in self.params_with_lora.items():
            eval(f'self.{param_name}').data -= self.merge_BA(param_name) * self.scaling
            
    
    def lora_train(self, mode: bool = True):
        if mode:
            if self.merged and self.r > 0:
            # Make sure that the weights are not merged
                self.sub_lora_data()
            self.merged = False
        else:
            if not self.merged and self.r > 0:
            # Merge the weights and mark it
                self.add_lora_data()
            self.merged = True 


class Embedding(nn.Embedding, LoRALayer):
    # LoRA implemented in a Embedding layer
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        r: int = 0,
        lora_alpha: int = 1,
        **kwargs
    ):
        nn.Embedding.__init__(self, num_embeddings, embedding_dim, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha)

        self.params_with_lora = {'weight': 'w'}
        if r > 0:
            self.register_lora_param()
        nn.Embedding.reset_parameters(self)
        self.init_lora_param()

    def init_lora_param(self):
        if hasattr(self, 'w_lora_A'):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.zeros_(self.w_lora_A)
            nn.init.normal_(self.w_lora_B)

    def train(self, mode: bool = True):
        nn.Embedding.train(self, mode)
        self.lora_train(mode)
        
    def forward(self, x: torch.Tensor, **kwargs):

        if self.r > 0 and not self.merged:
            self.merge_lora_param()
            result = nn.Embedding.forward(self, x, **kwargs)
            self.sub_lora_data()
            return result
        else:
            return nn.Embedding.forward(self, x, **kwargs)

class LinearLoRA(nn.Linear, LoRALayer):
    # LoRA implemented in a Linear layer
    def __init__(
        self, 
        existing_linear: nn.Linear,
        r: int = 0, 
        lora_alpha: int = 1, 
        fan_in_fan_out: bool = False,
        dropout_rate = 0.,
        **kwargs
    ):
        super().__init__(
            in_features=existing_linear.in_features, 
            out_features=existing_linear.out_features)
        
        self.load_state_dict(existing_linear.state_dict())
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, fan_in_fan_out=fan_in_fan_out)

        # Actual trainable parameters
        self.params_with_lora = {'weight': 'w'}
        if r > 0:
            self.register_lora_param()
        self.init_lora_param()
        self.weight.data = self.transpose(self.weight.data)
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)
        else:
            self.dropout = None

    def train(self, mode: bool = True):
        super().train(mode)     
        self.lora_train(mode)

        
    def forward(self, x: torch.Tensor, **kwargs):
        
        if self.dropout is None: # do as before
            if self.r > 0 and not self.merged:
                self.merge_lora_param()
                result = nn.Linear.forward(self, x, **kwargs)
                self.sub_lora_data()
                return result
            else:
                return nn.Linear.forward(self, x, **kwargs)
            
        # Compute the original linear transformation
        original_output = nn.Linear.forward(self, x)

        if self.training and self.dropout.p > 0:
            x = self.dropout(x)
        
        if self.r > 0 and not self.merged:
            lora_adjustment = torch.matmul(x,self.merge_BA('weight').transpose(0, 1)) * self.scaling 
            result = original_output + lora_adjustment
        else:
            result = original_output
        return result

class Conv1d(nn.Conv1d, LoRALayer):
    # LoRA implemented in a Conv1d layer
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int,
        kernel_size: int,
        r: int = 0, 
        lora_alpha: int = 1, 
        **kwargs
    ):
        nn.Conv1d.__init__(self, in_channels, out_channels, kernel_size, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha)

        assert type(kernel_size) is int
        # Actual trainable parameters
        self.params_with_lora = {'weight': 'w'}
        if r > 0:
            self.w_lora_A = nn.Parameter(
                self.weight.new_zeros((r*kernel_size, in_channels*kernel_size))
            )
            self.w_lora_B = nn.Parameter(
                self.weight.new_zeros((out_channels//self.groups*kernel_size, r*kernel_size))
            )
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
        nn.Conv1d.reset_parameters(self)
        self.init_lora_param()

    def train(self, mode: bool = True):
        nn.Conv1d.train(self, mode)      
        self.lora_train(mode)

    def forward(self, x: torch.Tensor, **kwargs):

        if self.r > 0 and not self.merged:
            self.merge_lora_param()
            result = nn.Conv1d.forward(self, x, **kwargs)
            self.sub_lora_data()
            return result
        else:
            return nn.Conv1d.forward(self, x, **kwargs)

class Conv2d(nn.Conv2d, LoRALayer):
    # LoRA implemented in a Conv2d layer
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int,
        kernel_size: int,
        r: int = 0, 
        lora_alpha: int = 1, 
        **kwargs
    ):
        nn.Conv2d.__init__(self, in_channels, out_channels, kernel_size, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha)

        assert type(kernel_size) is int
        # Actual trainable parameters
        self.params_with_lora = {'weight': 'w'}
        if r > 0:
            self.w_lora_A = nn.Parameter(
                self.weight.new_zeros((r*kernel_size, in_channels*kernel_size))
            )
            self.w_lora_B = nn.Parameter(
                self.weight.new_zeros((out_channels//self.groups*kernel_size, r*kernel_size))
            )
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
        nn.Conv2d.reset_parameters(self)
        self.init_lora_param()

    def train(self, mode: bool = True):
        nn.Conv2d.train(self, mode)      
        self.lora_train(mode)

    def forward(self, x: torch.Tensor, **kwargs):

        if self.r > 0 and not self.merged:
            self.merge_lora_param()
            result = nn.Conv2d.forward(self, x, **kwargs)
            self.sub_lora_data()
            return result
        else:
            return nn.Conv2d.forward(self, x, **kwargs)

class Conv3d(nn.Conv3d, LoRALayer):
    # LoRA implemented in a Conv3d layer
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int,
        kernel_size: int,
        r: int = 0, 
        lora_alpha: int = 1, 
        **kwargs
    ):
        nn.Conv3d.__init__(self, in_channels, out_channels, kernel_size, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha)

        assert type(kernel_size) is int
        # Actual trainable parameters
        self.params_with_lora = {'weight': 'w'}
        if r > 0:
            self.w_lora_A = nn.Parameter(
                self.weight.new_zeros((r*kernel_size, in_channels*kernel_size))
            )
            self.w_lora_B = nn.Parameter(
                self.weight.new_zeros((out_channels//self.groups*kernel_size, r*kernel_size))
            )
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
        nn.Conv3d.reset_parameters(self)
        self.init_lora_param()

    def train(self, mode: bool = True):
        nn.Conv3d.train(self, mode)      
        self.lora_train(mode)

    def forward(self, x: torch.Tensor, **kwargs):

        if self.r > 0 and not self.merged:
            self.merge_lora_param()
            result = nn.Conv3d.forward(self, x, **kwargs)
            self.sub_lora_data()
            return result
        else:
            return nn.Conv3d.forward(self, x, **kwargs)




class PlainMultiheadAttentionLoRA(nn.Module):
    def __init__(
            self,
            existing_mha: nn.MultiheadAttention,
            enable_lora: list = ['q', 'k', 'v', 'o'],
            r: int = 0, 
            lora_alpha: int = 1, 
            dropout_rate:float = 0.,offset_groups=4,
            **kwargs
        ):
        super().__init__()

        self.dropout = 0 # this module is not used to retrain the main block
        self.embed_dim = existing_mha.embed_dim
        self.kdim = existing_mha.kdim
        self.vdim = existing_mha.vdim
        self._qkv_same_embed_dim = existing_mha._qkv_same_embed_dim
        self.num_heads = existing_mha.num_heads
        self.batch_first = existing_mha.batch_first
        self.head_dim = existing_mha.head_dim
        #self.qkv = nn.Linear(self.embed_dim, self.embed_dim * 3, bias=existing_mha.in_proj_bias is not None)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=existing_mha.in_proj_bias is not None)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=existing_mha.in_proj_bias is not None)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=existing_mha.in_proj_bias is not None)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim, bias=existing_mha.out_proj.bias is not None)
        #+++deformable
        #self.offset_groups = offset_groups
        #self.offset_predictor = OffsetPredictor(
            #self.embed_dim, 
            #self.num_heads,
            #offset_groups
        #)

        #self.txt_w = nn.Parameter((197 ** -0.5) * torch.randn(197, 1))


        # Initialize parameters
        with torch.no_grad():
            
            # Extract the existing weights and biases
            existing_weight = existing_mha.in_proj_weight.data
            existing_bias = existing_mha.in_proj_bias.data if existing_mha.in_proj_bias is not None else None

            # Initialize q_proj
            self.q_proj.weight.data.copy_(existing_weight[:self.embed_dim, :])
            if existing_bias is not None:
                self.q_proj.bias.data.copy_(existing_bias[:self.embed_dim])

            # Initialize k_proj
            self.k_proj.weight.data.copy_(existing_weight[self.embed_dim:2*self.embed_dim, :])
            if existing_bias is not None:
                self.k_proj.bias.data.copy_(existing_bias[self.embed_dim:2*self.embed_dim])

            # Initialize v_proj
            self.v_proj.weight.data.copy_(existing_weight[2*self.embed_dim:, :])
            if existing_bias is not None:
                self.v_proj.bias.data.copy_(existing_bias[2*self.embed_dim:])

            # Initialize proj
            self.proj.weight.data.copy_(existing_mha.out_proj.weight.data)
            if self.proj.bias is not None:
                self.proj.bias.data.copy_(existing_mha.out_proj.bias.data)

        #self.scaled_dot_product_attention = F.scaled_dot_product_attention
        
        
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, dropout_rate=dropout_rate)
        
        # Init qkv as a new lora linear layer 
        for item in enable_lora:
            if item == 'q':
                self.q_proj = LinearLoRA(self.q_proj,
                                         r=r,
                                         lora_alpha=lora_alpha,
                                         fan_in_fan_out=False,
                                         dropout_rate = dropout_rate)
            elif item == 'k':
                self.k_proj = LinearLoRA(self.k_proj,
                                         r=r,
                                         lora_alpha=lora_alpha,
                                         fan_in_fan_out=False,
                                         dropout_rate = dropout_rate)
            elif item == 'v':
                self.v_proj = LinearLoRA(self.v_proj,
                                         r=r,
                                         lora_alpha=lora_alpha,
                                         fan_in_fan_out=False,
                                         dropout_rate = dropout_rate)
            elif item == 'o':
                self.proj = LinearLoRA(self.proj,
                                         r=r,
                                         lora_alpha=lora_alpha,
                                         fan_in_fan_out=False,
                                         dropout_rate = dropout_rate)
    

    def scaled_dot_product_attention(self, query, key, value, attn_mask=None, dropout_p=0.0, 
            is_causal=False, scale=None, enable_gqa=False, params=None) -> torch.Tensor:
      
        L, S = query.size(-2), key.size(-2)
        scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
        attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
        if is_causal:
            assert attn_mask is None
            temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
            attn_bias.to(query.dtype)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
            else:
                attn_bias = attn_mask + attn_bias

        if enable_gqa:
            key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
            value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)
        '''
        B, H, L, C = query.shape
        G = offsets.size(3)
        # 1. 调整offsets维度为[B, H, L, G, 2]
        offsets = offsets.permute(1, 2, 0, 3, 4)  # [B, H, L, G, 2]
        print('offset',offsets.shape)
    
        # 2. 生成归一化参考网格
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, L, device=query.device),
            torch.linspace(-1, 1, L, device=query.device)
        )
        print( grid_y.shape, grid_x.shape )
        
        reference_points = torch.stack((grid_x, grid_y), dim=-1)  # [L, L, 2]
        print(reference_points.view(1, 1, L, L, 2).shape)
        exit()
    
        # 3. 应用偏移量
        sampling_points = reference_points.view(1, 1, L, L, 2) + offsets  # [B, H, L, G, 2]
    
        # 4. 双线性采样特征
        def bilinear_sample(feat):
            # feat: [B, H, L, C] -> [B*H, C, 1, L]
            feat = feat.permute(0, 1, 3, 2).reshape(B*H, C, 1, L)
            # points: [B*H, L*G, 1, 2]
            points = sampling_points.reshape(B*H, L*G, 1, 2)
            sampled = F.grid_sample(
                feat, points,
                mode='bilinear', align_corners=True
            )  # [B*H, C, 1, L*G]
            return sampled.reshape(B, H, C, L, G).permute(0, 1, 3, 4, 2)  # [B, H, L, G, C]
    
        sampled_key = bilinear_sample(key)
        sampled_value = bilinear_sample(value)
        print(sampled_key.shape)
        exit()
        # 5. 计算注意力权重
        scale = math.sqrt(C)
        attn = (query.unsqueeze(3) @ sampled_key.transpose(-2, -1)) / scale  # [B, H, L, G]
    
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask, float("-inf"))
    
        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=dropout_p, training=query.requires_grad)
    
        # 6. 输出聚合
        output = (attn.unsqueeze(-1) * sampled_value).sum(dim=3)  # [B, H, L, C]
        #return output
        '''

        
        #print(query.shape)
        attn_weight = query @ key.transpose(-2, -1) * scale_factor
        
        
        attn_weight += attn_bias


        #attn_weight = attn_weight * 1.5
        '''
        if self.training:
            if True:#params.aux_container['is_new_epoch']:
                rand = torch.rand(attn_weight.shape[0]).cuda()
                # probability for 0
                thresh = 0.0001
                temp = torch.sign(torch.sign(torch.sign(rand - thresh) + 0.5) + 1) # {0, 1}
                self.temp = temp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            print(self.temp.shape)
            attn_weight = attn_weight * self.temp
        '''

        if attn_weight.shape[-1] == 77:
            '''
            print(attn_weight.shape)
            entropy = self.calculate_token_entropy(attn_weight)
            print(entropy.shape)
            # 选择topk高熵token
            k = max(1, int(77 * 0.1))
            _, topk_indices = torch.topk(entropy, k=k, dim=-1)
            print(topk_indices.shape)
            exit()
            # 创建temperature矩阵
            temperature = torch.full_like(attn_weight, 1.0)
        
            # 对高熵token应用更高的temperature
         
                temperature.scatter_(
                    dim=-1,
                    index=topk_indices[head_idx].unsqueeze(-1),
                    value=2.0
           
        
            # 应用temperature缩放
            attn_weight = attn_weight / temperature
            exit()
        
            
                )
            exit()
            #add entropy tokens temperature in text branch
            '''
            '''
            if True:#self.training== True:
                
                batch, heads, seq, _ = attn_weight.shape #5,8,77,77
                #print(attn_weight.shape)
                x = params.aux_container['x_beforeattn'] # [t, b, c]
                probs = F.softmax(x, dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)  # [N,5]
                #print(entropy.shape)
                # 熵值转温度系数 (0.1-1.0范围)
                k = max(1, int(77 * 0.1))
                _, topk_indices = torch.topk(entropy, k=k, dim=0)
                temperature = torch.full_like(entropy, 1.0) #[77,5]
                temperature.scatter_(
                    dim=0,
                    index=topk_indices,
                    value=2.0)
                #print(temperature.shape)
                temperature = temperature.transpose(0,1).unsqueeze(1).unsqueeze(-1).expand(-1, heads, -1, seq)
                
                #print(temperature.shape)
                #exit()
                

                #temperature = 0.1 + 0.9 * (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-10)
                
                #temperature = temperature.transpose(0,1).unsqueeze(1).unsqueeze(-1).expand(-1, heads, -1, seq) # [B, N, 1, 1]
                # 温度缩放注意力
                #print(temperature.shape)
                #print(attn_weight.shape)
                #exit()
                attn_weight  = attn_weight  * temperature
                #print( attn_weight.shape)
                #exit()
            #add entropy tokens temperature in text branch
            '''


            #print('text',attn_weight.shape) [5, 8, 77, 77]
            # text branch
            attn_weight = torch.softmax(attn_weight, dim=-1) # [b, h, t, t]
            dropout_p = params.text_attn_drop_rate #0.1
            attn_weight = torch.dropout(attn_weight, dropout_p, train=self.training)
            #attn_weight = attn_weight / (attn_weight.sum(dim=-1, keepdim=True) + 0.0000001)
            return attn_weight @ value

        else:
            if params.aux_container['visual_block_id'] ==0 and self.training== True:
                
                batch, heads, seq, _ = attn_weight.shape #5,8,77,77
                #print(attn_weight.shape)
                x = params.aux_container['x_beforeattn'] # [t, b, c]
                probs = F.softmax(x, dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)  # [N,5]
                #print(entropy.shape)
                # 熵值转温度系数 (0.1-1.0范围)
                k = max(1, int(197 * 0.2))
                _, topk_indices = torch.topk(entropy, k=k, dim=0)
                temperature = torch.full_like(entropy, 1.0) #[77,5]
                temperature.scatter_(
                    dim=0,
                    index=topk_indices,
                    value=0.5)
                #print(temperature.shape)
                temperature = temperature.transpose(0,1).unsqueeze(1).unsqueeze(-1).expand(-1, heads, -1, seq)
                
                #print(temperature.shape)
                #exit()
                

                #temperature = 0.1 + 0.9 * (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-10)
                
                #temperature = temperature.transpose(0,1).unsqueeze(1).unsqueeze(-1).expand(-1, heads, -1, seq) # [B, N, 1, 1]
                # 温度缩放注意力
                #print(temperature.shape)
                #print(attn_weight.shape)
                #exit()
                attn_weight  = attn_weight  * temperature
                #print( attn_weight.shape)
                #exit()
            
            ##add entropy tokens temperature in vision branch
            
            #if True:
                #print(attn_weight.shape)
                #+++ 计算token熵值
                #batch, heads, seq, _ = attn_weight.shape
                #x = params.aux_container['x_afterln_beforeattn'] # [t, b, c]
                #probs = F.softmax(x, dim=-1)
                #entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)  # [n,b ]
                #print(entropy.mean(dim=0))
                #print(entropy[0,:].mean(dim=0))
                # 熵值转温度系数 (0.1-1.0范围)
                #temperature = 0.1 + 0.9 * (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-10)
                #print(temperature.shape,temperature)
               
                #temperature = temperature.transpose(0,1).unsqueeze(1).unsqueeze(-1).expand(-1, heads, -1, seq) # [B, N, 1, 1]
                # 温度缩放注意力
                #print(temperature.shape)
                #print(attn_weight.shape)
                #exit()
                #attn_weight  = attn_weight  / temperature
                #print( attn_weight.shape)
                #exit()
            
            
        
        

            #print('vision',attn_weight.shape) [25, 12, 197, 197] 拼接[25, 12, 202, 202]
            # vision branch                     
            attn_weight = torch.softmax(attn_weight, dim=-1) # [b, h, t, t] #0.2 drop rate
            dropout_p = params.visual_attn_drop_rate #if params.aux_container['visual_block_id'] >= params.aux_param2 else 0

            '''
            if self.training == False:
                #density = torch.norm(F.normalize(attn_weight, dim=-1), p=1, dim=-1) # [b, h, t]
                #values = density
                x = params.aux_container['x'] # [t, b, c]
                ln_post = params.aux_container['ln_post']
                x = ln_post(x)
                x = x @ params.aux_container['v_proj'] # [t, b, ct]
                x = F.normalize(x, dim=-1)

                txt_feat = params.aux_container['txt_feat'] # [cps, ct]
                txt_feat = F.normalize(txt_feat, dim=-1)
                values = x @ txt_feat.t() # [t, b, cps]

                if 'values_%d'%params.aux_container['visual_block_id'] not in params.aux_container.keys():
                    params.aux_container['values_%d'%params.aux_container['visual_block_id']] = []
                params.aux_container['values_%d'%params.aux_container['visual_block_id']].append(values.max(dim=-1)[0].mean().detach().cpu().numpy())
            '''
            '''
            lower_p = 0.0; upper_p = 1.0
            min_sim = params.aux_param; max_sim = params.aux_param2
            
            x = params.aux_container['x'] # [t, b, c]
            ln_post = params.aux_container['ln_post']
            x = ln_post(x)
            x = x @ params.aux_container['v_proj'] # [t, b, ct]
            x = F.normalize(x, dim=-1)

            txt_feat = params.aux_container['txt_feat'] # [cps, ct]
            txt_feat = F.normalize(txt_feat, dim=-1)
            sims = x @ txt_feat.t() # [t, b, cps]
            val = float(sims.max(dim=-1)[0].mean().detach().cpu())

            dropout_p = lower_p + (val - min_sim) / (max_sim - min_sim) * (upper_p - lower_p)
            #print(dropout_p, val, min_sim, max_sim)
            dropout_p = np.clip(dropout_p, 0.0, 1.0)
            '''

            if True:#attn_weight.shape[-1] == 197:
                attn_weight = torch.dropout(attn_weight, dropout_p, train=self.training)

                #if self.training:
                #    random_tensor = torch.rand_like(attn_weight)
                #    drop_mask = (random_tensor <= dropout_p).float()
                #    attn_weight = attn_weight * (1 - drop_mask * params.aux_param2) 


                attn_weight = attn_weight / attn_weight.sum(dim=-1, keepdim=True)

                '''
                if params.aux_container['visual_block_id'] >= params.aux_param2:
                    x = params.aux_container['x'] # [t, b, c]
                    ln_post = params.aux_container['ln_post']
                    x = ln_post(x)
                    x = x @ params.aux_container['v_proj'] # [t, b, ct]
                    x = F.normalize(x, dim=-1)

                    txt_feat = params.aux_container['txt_feat'] # [cps, ct]
                    txt_feat = F.normalize(txt_feat, dim=-1)
                    sims = x @ txt_feat.t().detach() # [t, b, cps]
                    
                    val = sims.max(dim=-1)[0].t() # [b, t]
                    thresh = val.mean() # scale dropout_p to thresh
                    val = (val - val.mean()) * params.aux_param + val.mean()

                    val = dropout_p / thresh * val
                    
                    if True:#self.training:
                        random_tensor = torch.rand_like(attn_weight)
                        drop_prob = val.unsqueeze(1).unsqueeze(1) # [b, 1, 1, t]
                        #drop_prob = val.unsqueeze(1).unsqueeze(-1) # [b, 1, t, -1]
                        drop_mask = (random_tensor <= drop_prob).float()
                        attn_weight = attn_weight * (1 - drop_mask) / (1 - drop_prob + 0.000001)
                '''
            else:
                
                cps = 5
                ori_attn = attn_weight[:,:,:,:-cps]
                cps_attn = attn_weight[:,:,:,-cps:]
                ori_attn = torch.dropout(ori_attn, dropout_p, train=self.training)
                attn_weight = torch.cat([ori_attn, cps_attn], dim=-1)
                
                '''
                if self.training:
                    cps = 5
                    cps_attn = attn_weight[:,:,:-cps,-cps:]
                    keep_prob = cps_attn.sum(-1).mean(1) # [b, t]

                    ori_attn = attn_weight[:,:,:-cps,:-cps] # [b, h, t, t]
                    a_attn = attn_weight[:,:,-cps:,:] # [b, h, cps, t + cps]
                    b_attn = attn_weight[:,:,:-cps,-cps:] # [b, h, t, cps]
                    
                    keep_prob = (keep_prob.max(dim=-1, keepdim=True)[0] - keep_prob) / (keep_prob.max(dim=-1, keepdim=True)[0] - keep_prob.min(dim=-1, keepdim=True)[0])
                    #print(keep_prob)
                    drop_prob = 1 - keep_prob

                    drop_prob = drop_prob * dropout_p
                    random_tensor = torch.rand_like(drop_prob)
                    drop_mask = (random_tensor <= drop_prob).float()
                    ori_attn = ori_attn * (1 - drop_mask.unsqueeze(1).unsqueeze(1)) / (1 - drop_prob.unsqueeze(1).unsqueeze(1) + 0.000001)

                    attn_weight = torch.cat([torch.cat([ori_attn, b_attn], dim=-1), a_attn], dim=-2) # [t+cps, t+cps]
                '''
                
            return attn_weight @ value
            '''
            cps = 5
            #max_attn, _ = attn_weight.max(dim=-1, keepdim=True) # [b, h, t', 1]
            #attn_weight = attn_weight - max_attn

            #attn_weight = attn_weight.exp() / torch.sum(attn_weight.exp() , dim=-1, keepdim=True)
            ori_attn = attn_weight[:,:,:, :-cps] # [b, h, t', t], t = t' - cps
            cps_attn = attn_weight[:,:,:,-cps:] # [b, h, t', cps]

            txt_w = torch.sum(cps_attn[:,:,:-cps,:].permute(0, 1, 3, 2) @ self.txt_w.half().unsqueeze(0).unsqueeze(0), dim=[1,2,3]) # [b]

            attn_weight = attn_weight.exp() / (torch.sum(ori_attn.exp(), dim=-1, keepdim=True) + torch.sum(cps_attn.exp(), dim=-1, keepdim=True)) * torch.sigmoid(txt_w).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) # [b, h, t', t']
            
            # value: [b, h, t', c]
            return attn_weight @ value # [b, h, t', t']
            '''

    def compute_token_entropy(attn_weight):
        # attn_weight形状: [batch, heads, seq, seq]
        batch, heads, seq, _ = attn_weight.shape
    
        # 计算每个token作为query时的注意力分布熵
        entropy = -torch.sum(attn_weight * torch.log(attn_weight + 1e-9), dim=-1)  # [25,12,197]
    
        # 平均多头熵值
        mean_entropy = entropy.mean(dim=1)  # [25,197]
    
        # 归一化处理（保留batch维度）
        min_e = mean_entropy.min(dim=1, keepdim=True)[0]
        max_e = mean_entropy.max(dim=1, keepdim=True)[0]
        norm_entropy = (mean_entropy - min_e) / (max_e - min_e + 1e-9)  # [25,197]
    
        # 动态温度生成（高熵->高温，低熵->低温）
        base_temp = 1.0  # 基础温度值
        temp_scale = 2.0  # 温度变化幅度
        dynamic_temp = base_temp + temp_scale * norm_entropy  # [25,197]
    
        # 扩展为多头注意力需要的形状
        dynamic_temp = dynamic_temp.unsqueeze(1).unsqueeze(-1)  # [25,1,197,1]
        dynamic_temp = dynamic_temp.expand(-1, heads, -1, seq)  # [25,12,197,197]
    
        return dynamic_temp
    def forward_module(
            self,
            query,
            key,
            value,
            key_padding_mask=None,
            need_weights=True,
            attn_mask=None,
            average_attn_weights=True,
            is_causal=False,
            params=None):
        
        if attn_mask is not None and is_causal:
            raise AssertionError("Only allow causal mask or attn_mask")
        is_batched = query.dim() == 3
        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="attn_mask",
            target_type=query.dtype
        )

        if self.batch_first and is_batched:
            if key is value:
                if query is key:
                    query = key = value = query.transpose(1, 0)
                else:
                    query, key = [x.transpose(1, 0) for x in (query, key)]
                    value = key
            else:
                query, key, value = [x.transpose(1, 0) for x in (query, key, value)]

        tgt_len, bsz, embed_dim = query.shape
        src_len, _, _ = key.shape
        """
        E = query.size(-1)
        qkv = self.qkv(query)
        qkv = qkv.unflatten(-1, (3, E)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]
        """
        #print('oriq',query.shape)
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        #print('oriq',q.shape)
        #offsets = self.offset_predictor(query)
        #print('offfset',offsets.shape)
        
        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=F._none_or_dtype(key_padding_mask),
            other_name="key_padding_mask",
            target_type=q.dtype,
            check_other=False,
        )

        if attn_mask is not None:
            # ensure attn_mask's dim is 3
            if attn_mask.dim() == 2:
                correct_2d_size = (tgt_len, src_len)
                if attn_mask.shape != correct_2d_size:
                    raise RuntimeError(
                        f"The shape of the 2D attn_mask is {attn_mask.shape}, but should be {correct_2d_size}.")
                attn_mask = attn_mask.unsqueeze(0)
            elif attn_mask.dim() == 3:
                correct_3d_size = (bsz * self.num_heads, tgt_len, src_len)
                if attn_mask.shape != correct_3d_size:
                    raise RuntimeError(
                        f"The shape of the 3D attn_mask is {attn_mask.shape}, but should be {correct_3d_size}.")
            else:
                raise RuntimeError(f"attn_mask's dimension {attn_mask.dim()} is not supported")

        if attn_mask is not None:
            if attn_mask.size(0) == 1 and attn_mask.dim() == 3:
                attn_mask = attn_mask.unsqueeze(0)
            else:
                attn_mask = attn_mask.view(bsz, self.num_heads, -1, src_len)

        dropout_p = self.dropout if self.training else 0.

        q = q.view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.view(src_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.view(src_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        src_len = k.size(1)
        q = q.view(bsz, self.num_heads, tgt_len, self.head_dim)
        k = k.view(bsz, self.num_heads, src_len, self.head_dim)
        v = v.view(bsz, self.num_heads, src_len, self.head_dim)
        #print('beforeatt',q.shape)
       
       

        attn_output = self.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p, is_causal, params=params)
        attn_output = attn_output.permute(2, 0, 1, 3).contiguous().view(bsz * tgt_len, embed_dim)
        attn_output = self.proj(attn_output)
        attn_output = attn_output.view(tgt_len, bsz, attn_output.size(1))
        if self.batch_first and is_batched:
            return attn_output.transpose(1, 0), None
        return attn_output, None  

    def train(self, mode: bool = True):
        super().train(mode)
        #self.lora_train(mode)  

    def forward(self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            **kwargs):       

        return self.forward_module(query, key, value, **kwargs) 
        
    def calculate_token_entropy(self, logits):
        """计算每个token位置的熵值"""
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -torch.sum(probs * log_probs, dim=-1)
        return entropy

class MergedLinear(nn.Linear, LoRALayer):
    # LoRA implemented in a dense layer
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        r: int = 0, 
        lora_alpha: int = 1, 
        enable_lora: List[bool] = [False],
        fan_in_fan_out: bool = False,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha)

        assert out_features % len(enable_lora) == 0, \
            'The length of enable_lora must divide out_features'
        self.enable_lora = enable_lora
        # Actual trainable parameters
        self.params_with_lora = {'weight': 'w'}
        if r > 0 and any(enable_lora):
            self.w_lora_A = nn.Parameter(
                self.weight.new_zeros((r * sum(enable_lora), in_features)))
            self.w_lora_B = nn.Parameter(
                self.weight.new_zeros((out_features // len(enable_lora) * sum(enable_lora), r))
            ) # weights for Conv1D with groups=sum(enable_lora)
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
            # Compute the indices
            self.lora_ind = self.weight.new_zeros(
                (out_features, ), dtype=torch.bool
            ).view(len(enable_lora), -1)
            self.lora_ind[enable_lora, :] = True
            self.lora_ind = self.lora_ind.view(-1)
        nn.Linear.reset_parameters(self)
        self.init_lora_param()
        self.weight.data = self.transpose(self.weight.data)

    def zero_pad(self, x):
        result = x.new_zeros((len(self.lora_ind), *x.shape[1:]))
        result[self.lora_ind] = x
        return result

    def merge_BA(self, param_name: str):
        lora_name = self.params_with_lora[param_name]
        delta_w = F.conv1d(
            eval(f'self.{lora_name}_lora_A').unsqueeze(0), 
            eval(f'self.{lora_name}_lora_B').unsqueeze(-1), 
            groups=sum(self.enable_lora)
        ).squeeze(0)
        return self.transpose(self.zero_pad(delta_w))

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        self.lora_train(mode)        

    def forward(self, x: torch.Tensor, **kwargs):

        if self.r > 0 and not self.merged:
            self.merge_lora_param()
            result = nn.Linear.forward(self, x, **kwargs)
            self.sub_lora_data()
            return result
        else:
            return nn.Linear.forward(self, x, **kwargs)

#++offset
class OffsetPredictor(nn.Module):
    def __init__(self, embed_dim, num_heads, offset_groups=4):
        super().__init__()
        self.offset_net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, num_heads * offset_groups * 2)  # 每个头预测(Δx,Δy)
        )
        self.num_heads = num_heads
        self.offset_groups = offset_groups

    def forward(self, x):
        # x: [L, B, C]
        #print('numhead',self.num_heads)
        offsets = self.offset_net(x)  # [L, B, H*G*2]
        return offsets.view(x.size(0), x.size(1), self.num_heads, self.offset_groups, 2)  # [L, B, H, G, 2]
