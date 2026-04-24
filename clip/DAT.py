import torch, einops
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
try:
    from timm.layers import trunc_normal_
except ImportError:
    from timm.models.layers import trunc_normal_
import math

class LayerNormProxy(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = einops.rearrange(x, 'b c h w -> b h w c')
        x = self.norm(x)
        return einops.rearrange(x, 'b h w c -> b c h w')


class DAttention(nn.Module):
    def __init__(
            self, channel, q_size, n_heads=8,  n_groups=4,
            attn_drop=0.0, proj_drop=0.0, stride=1,
            offset_range_factor=4, use_pe=True, dwc_pe=True,
            no_off=False, fixed_pe=False, ksize=3, log_cpb=False,
    ):
        super().__init__()
        n_head_channels = channel // n_heads
        self.dwc_pe = dwc_pe
        self.n_head_channels = n_head_channels
        self.scale = self.n_head_channels ** -0.5
        self.n_heads = n_heads
        self.q_h, self.q_w = q_size
        self.kv_h, self.kv_w = self.q_h // stride, self.q_w // stride
        self.nc = n_head_channels * n_heads
        self.n_groups = n_groups
        self.n_group_channels = self.nc // self.n_groups
        self.n_group_heads = self.n_heads // self.n_groups
        self.use_pe = use_pe
        self.fixed_pe = fixed_pe
        self.no_off = no_off
        self.offset_range_factor = offset_range_factor
        self.ksize = ksize
        self.log_cpb = log_cpb
        self.stride = stride
        kk = self.ksize
        pad_size = kk // 2 if kk != stride else 0

        self.conv_offset = nn.Sequential(
            nn.Conv2d(self.n_group_channels, self.n_group_channels, kk, stride, pad_size, groups=self.n_group_channels),
            LayerNormProxy(self.n_group_channels),
            nn.GELU(),
            nn.Conv2d(self.n_group_channels, 2, 1, 1, 0, bias=False)
        )
        if self.no_off:
            for m in self.conv_offset.parameters():
                m.requires_grad_(False)

        self.proj_q = nn.Conv2d(
            self.nc, self.nc,
            kernel_size=1, stride=1, padding=0
        )

        self.proj_k = nn.Conv2d(
            self.nc, self.nc,
            kernel_size=1, stride=1, padding=0
        )

        self.proj_v = nn.Conv2d(
            self.nc, self.nc,
            kernel_size=1, stride=1, padding=0
        )

        self.proj_out = nn.Conv2d(
            self.nc, self.nc,
            kernel_size=1, stride=1, padding=0
        )

        self.proj_drop = nn.Dropout(proj_drop, inplace=True)
        self.attn_drop = nn.Dropout(attn_drop, inplace=True)

        if self.use_pe and not self.no_off:
            if self.dwc_pe:
                self.rpe_table = nn.Conv2d(
                    self.nc, self.nc, kernel_size=3, stride=1, padding=1, groups=self.nc)
            elif self.fixed_pe:
                self.rpe_table = nn.Parameter(
                    torch.zeros(self.n_heads, self.q_h * self.q_w, self.kv_h * self.kv_w)
                )
                trunc_normal_(self.rpe_table, std=0.01)
            elif self.log_cpb:
                # Borrowed from Swin-V2
                self.rpe_table = nn.Sequential(
                    nn.Linear(2, 32, bias=True),
                    nn.ReLU(inplace=True),
                    nn.Linear(32, self.n_group_heads, bias=False)
                )
            else:
                self.rpe_table = nn.Parameter(
                    torch.zeros(self.n_heads, self.q_h * 2 - 1, self.q_w * 2 - 1)
                )
                trunc_normal_(self.rpe_table, std=0.01)
        else:
            self.rpe_table = None

    @torch.no_grad()
    def _get_ref_points(self, H_key, W_key, B, dtype, device):

        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_key - 0.5, H_key, dtype=dtype, device=device),
            torch.linspace(0.5, W_key - 0.5, W_key, dtype=dtype, device=device),
            indexing='ij'
        )
        ref = torch.stack((ref_y, ref_x), -1)
        ref[..., 1].div_(W_key - 1.0).mul_(2.0).sub_(1.0)
        ref[..., 0].div_(H_key - 1.0).mul_(2.0).sub_(1.0)
        ref = ref[None, ...].expand(B * self.n_groups, -1, -1, -1)  # B * g H W 2

        return ref

    @torch.no_grad()
    def _get_q_grid(self, H, W, B, dtype, device):

        ref_y, ref_x = torch.meshgrid(
            torch.arange(0, H, dtype=dtype, device=device),
            torch.arange(0, W, dtype=dtype, device=device),
            indexing='ij'
        )
        ref = torch.stack((ref_y, ref_x), -1)
        ref[..., 1].div_(W - 1.0).mul_(2.0).sub_(1.0)
        ref[..., 0].div_(H - 1.0).mul_(2.0).sub_(1.0)
        ref = ref[None, ...].expand(B * self.n_groups, -1, -1, -1)  # B * g H W 2

        return ref

    def forward(self, x):

        B, C, H, W = x.size()
        dtype, device = x.dtype, x.device

        q = self.proj_q(x)
        q_off = einops.rearrange(q, 'b (g c) h w -> (b g) c h w', g=self.n_groups, c=self.n_group_channels)
        offset = self.conv_offset(q_off).contiguous()  # B * g 2 Hg Wg
        Hk, Wk = offset.size(2), offset.size(3)
        n_sample = Hk * Wk

        if self.offset_range_factor >= 0 and not self.no_off:
            offset_range = torch.tensor([1.0 / (Hk - 1.0), 1.0 / (Wk - 1.0)], device=device).reshape(1, 2, 1, 1)
            offset = offset.tanh().mul(offset_range).mul(self.offset_range_factor)

        offset = einops.rearrange(offset, 'b p h w -> b h w p')
        reference = self._get_ref_points(Hk, Wk, B, dtype, device)

        if self.no_off:
            offset = offset.fill_(0.0)

        if self.offset_range_factor >= 0:
            pos = offset + reference
        else:
            pos = (offset + reference).clamp(-1., +1.)

        if self.no_off:
            x_sampled = F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride)
            assert x_sampled.size(2) == Hk and x_sampled.size(3) == Wk, f"Size is {x_sampled.size()}"
        else:
            x_sampled = F.grid_sample(
                input=x.reshape(B * self.n_groups, self.n_group_channels, H, W),
                grid=pos[..., (1, 0)],  # y, x -> x, y
                mode='bilinear', align_corners=True)  # B * g, Cg, Hg, Wg

        x_sampled = x_sampled.reshape(B, C, 1, n_sample)

        q = q.reshape(B * self.n_heads, self.n_head_channels, H * W)
        k = self.proj_k(x_sampled).reshape(B * self.n_heads, self.n_head_channels, n_sample)
        v = self.proj_v(x_sampled).reshape(B * self.n_heads, self.n_head_channels, n_sample)

        attn = torch.einsum('b c m, b c n -> b m n', q, k)  # B * h, HW, Ns
        attn = attn.mul(self.scale)

        if self.use_pe and (not self.no_off):

            if self.dwc_pe:
                residual_lepe = self.rpe_table(q.reshape(B, C, H, W)).reshape(B * self.n_heads, self.n_head_channels,
                                                                              H * W)
            elif self.fixed_pe:
                rpe_table = self.rpe_table
                attn_bias = rpe_table[None, ...].expand(B, -1, -1, -1)
                attn = attn + attn_bias.reshape(B * self.n_heads, H * W, n_sample)
            elif self.log_cpb:
                q_grid = self._get_q_grid(H, W, B, dtype, device)
                displacement = (
                            q_grid.reshape(B * self.n_groups, H * W, 2).unsqueeze(2) - pos.reshape(B * self.n_groups,
                                                                                                   n_sample,
                                                                                                   2).unsqueeze(1)).mul(
                    4.0)  # d_y, d_x [-8, +8]
                displacement = torch.sign(displacement) * torch.log2(torch.abs(displacement) + 1.0) / np.log2(8.0)
                attn_bias = self.rpe_table(displacement)  # B * g, H * W, n_sample, h_g
                attn = attn + einops.rearrange(attn_bias, 'b m n h -> (b h) m n', h=self.n_group_heads)
            else:
                rpe_table = self.rpe_table
                rpe_bias = rpe_table[None, ...].expand(B, -1, -1, -1)
                q_grid = self._get_q_grid(H, W, B, dtype, device)
                displacement = (
                            q_grid.reshape(B * self.n_groups, H * W, 2).unsqueeze(2) - pos.reshape(B * self.n_groups,
                                                                                                   n_sample,
                                                                                                   2).unsqueeze(1)).mul(
                    0.5)
                attn_bias = F.grid_sample(
                    input=einops.rearrange(rpe_bias, 'b (g c) h w -> (b g) c h w', c=self.n_group_heads,
                                           g=self.n_groups),
                    grid=displacement[..., (1, 0)],
                    mode='bilinear', align_corners=True)  # B * g, h_g, HW, Ns

                attn_bias = attn_bias.reshape(B * self.n_heads, H * W, n_sample)
                attn = attn + attn_bias

        attn = F.softmax(attn, dim=2)
        attn = self.attn_drop(attn)

        out = torch.einsum('b m n, b c n -> b c m', attn, v)

        if self.use_pe and self.dwc_pe:
            out = out + residual_lepe
        out = out.reshape(B, C, H, W)

        y = self.proj_drop(self.proj_out(out))

        return y

class AffinePositionEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # 文本特征到仿射参数的映射网络
        self.affine_proj = nn.Sequential(
            nn.Linear(embed_dim, 4*num_heads),
            nn.Tanh()
        )
        
        # 基础位置编码
        self.register_buffer('position_ids', torch.arange(1024).unsqueeze(0))
        self.position_embeddings = nn.Embedding(1024, embed_dim)
        
    def forward(self, x, text_feats):
        """
        x: [batch, seq_len, embed_dim] 图像特征
        text_feats: [batch, embed_dim] 文本全局特征
        """
        B, L, C = x.shape
        device = x.device
        
        # 生成基础网格坐标
        grid_h = torch.linspace(-1, 1, int(math.sqrt(L)), device=device)
        grid_w = torch.linspace(-1, 1, int(math.sqrt(L)), device=device)
        grid = torch.stack(torch.meshgrid(grid_h, grid_w), dim=-1).reshape(1, L, 2)
        
        # 从文本生成仿射参数 [B, num_heads, 4]
        affine_params = self.affine_proj(text_feats).view(B, self.num_heads, 4)
        
        # 为每个注意力头生成变换后的坐标
        warped_grids = []
        for h in range(self.num_heads):
            theta = affine_params[:,h]
            # 构建仿射变换矩阵 [B, 2, 3]
            rot = theta[:,0].view(-1,1,1) * math.pi  # 旋转角度
            scale = theta[:,1:3].view(-1,1,2) + 1.0  # 缩放因子
            translate = theta[:,3].view(-1,1,1)      # 平移量
            
            # 组合变换矩阵
            sin_r = torch.sin(rot)
            cos_r = torch.cos(rot)
            transform = torch.cat([
                scale * cos_r, -scale * sin_r, translate * cos_r,
                scale * sin_r, scale * cos_r, translate * sin_r
            ], dim=-1).view(-1, 2, 3)
            
            # 应用仿射变换
            warped = F.affine_grid(transform, [B, 1, int(math.sqrt(L)), int(math.sqrt(L))])
            warped_grids.append(warped.view(B, L, 2))
        
        # 合并多头坐标并生成位置编码
        all_pos = []
        for h in range(self.num_heads):
            # 采样位置编码
            sampled_pos = F.grid_sample(
                self.position_embeddings.weight.unsqueeze(0).repeat(B,1,1).permute(0,2,1).view(B, C, int(math.sqrt(L)), int(math.sqrt(L))),
                warped_grids[h].view(B, int(math.sqrt(L)), int(math.sqrt(L)), 2),
                mode='bilinear', align_corners=True
            ).view(B, C, L).permute(0,2,1)
            all_pos.append(sampled_pos)
        
        # 平均多头位置编码
        pos_embed = torch.stack(all_pos, dim=2).mean(dim=2)
        
        return x + pos_embed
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
        print('numhead',self.num_heads)
        offsets = self.offset_net(x)  # [L, B, H*G*2]
        return offsets.view(x.size(0), x.size(1), self.num_heads, self.offset_groups, 2)  # [L, B, H, G, 2]

class TextConditionalPosition(nn.Module):
    def __init__(self, text_dim, num_heads, patch_size=16):
        super().__init__()
        self.offset_net = nn.Sequential(
            nn.Linear(text_dim, num_heads*2),  # 生成多头偏移量
            nn.Tanh()  # 限制偏移范围[-1,1]
        )
        self.scale_factors = nn.Parameter(torch.ones(num_heads)*0.5)
        
    def forward(self, img_feats, text_feats):
        """
        img_feats: [B, L, C] 图像特征序列
        text_feats: [B, C] 全局文本特征
        """
        B, L, C = img_feats.shape
        #print(img_feats.shape)
        offsets = self.offset_net(text_feats)#.view(B, -1, 3)  # [B,H,3]
        #offsets = offsets * self.scale_factors.unsqueeze(0)  # 控制幅度
        print(offsets.shape)
        exit()
        
        # 生成动态位置编码
        pos_embed = img_feats.new_zeros(B, L, C)
        for h in range(offsets.size(1)):
            dx, dy, scale = offsets[:,h].unbind(-1)
            # 应用仿射变换生成位置偏置
            #
            pos_embed += self._generate_affine_map(dx, dy, scale, L)
            
        return img_feats + pos_embed

    def _generate_affine_map(self, dx, dy, scale, length):
        """生成仿射变换位置编码"""
        # 实现细节省略...

class CrossModalAffinePE(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.patch_size = 16  # 假设原始patch大小
        
        # 文本特征处理
        self.text_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim//2),
            nn.GELU(),
            nn.Linear(embed_dim//2, num_heads*6)  # 每个头6个仿射参数
        )
        
        # 图像位置编码基础
        self.register_buffer('base_pos', self._init_position_embeddings(197))
    
    def _init_position_embeddings(self, seq_len):
        grid_size = int(math.sqrt(seq_len-1))  # 排除class token
        pos_h = torch.arange(grid_size, dtype=torch.float32) / grid_size
        pos_w = torch.arange(grid_size, dtype=torch.float32) / grid_size
        grid = torch.stack(torch.meshgrid(pos_h, pos_w), dim=-1)  # [H,W,2]
        grid = grid.reshape(-1, 2)  # [L-1,2]
        grid = torch.cat([torch.zeros(1,2), grid], dim=0)  # 添加class token位置
        return grid.unsqueeze(0)  # [1,L,2]
    
    def forward(self, img_feats, text_feats):
        """
        img_feats: [B,197,768]
        text_feats: [B,77,768] -> 平均池化为[B,768]
        """
        B = img_feats.size(0)
        device = img_feats.device
        
        # 文本特征处理
        text_global = text_feats.mean(dim=1)  # [B,768]
        affine_params = self.text_proj(text_global).view(B, self.num_heads, 6)  # [B,H,6]
        
        # 生成变换矩阵
        theta = affine_params.view(-1, 2, 3)  # [B*H,2,3]
        grid = self.base_pos.repeat(B*self.num_heads, 1, 1).to(device)  # [B*H,197,2]
        
        # 应用仿射变换
        warped_grid = F.affine_grid(theta, [B*self.num_heads, 1, 14, 14], align_corners=False)
        warped_grid = warped_grid.view(B, self.num_heads, 14*14, 2)
        
        # 处理class token位置
        class_grid = torch.zeros(B, self.num_heads, 1, 2, device=device)
        warped_grid = torch.cat([class_grid, warped_grid], dim=2)  # [B,H,197,2]
        
        # 生成位置编码
        pos_embed = F.grid_sample(
            img_feats.permute(0,2,1).view(B, 768, 1, 197).repeat(1,1,self.num_heads,1),
            warped_grid.unsqueeze(1),
            mode='bilinear', align_corners=False
        ).squeeze(2).permute(0,2,3,1)  # [B,197,H,C/H]
        
        return pos_embed.reshape(B, 197, 768)  # 合并多头
if __name__ == '__main__':
    x = torch.randn(25, 768, 14, 14).cuda()
    x1= torch.randn(25, 197, 768).cuda()
    y1= torch.randn(25, 77, 768).cuda()
    model = DAttention(768, q_size=(32,32)).cuda()
    out = model(x)
    model1 = CrossModalAffinePE().cuda()
    out1 = model1(x1,y1)
    print(out1.shape)