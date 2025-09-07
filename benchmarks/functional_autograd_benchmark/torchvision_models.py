                                              

                                                   

from collections import OrderedDict



import torch

from torch import nn

from torch.jit.annotations import Dict

from torch.nn import functional as F





try:

    from scipy.optimize import linear_sum_assignment



    scipy_available = True

except Exception:

    scipy_available = False





def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):

    

    return nn.Conv2d(

        in_planes,

        out_planes,

        kernel_size=3,

        stride=stride,

        padding=dilation,

        groups=groups,

        bias=False,

        dilation=dilation,

    )





def conv1x1(in_planes, out_planes, stride=1):

    

    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)





class BasicBlock(nn.Module):

    expansion = 1



    def __init__(

        self,

        inplanes,

        planes,

        stride=1,

        downsample=None,

        groups=1,

        base_width=64,

        dilation=1,

        norm_layer=None,

    ):

        super().__init__()

        if norm_layer is None:

            norm_layer = nn.BatchNorm2d

        if groups != 1 or base_width != 64:

            raise ValueError("BasicBlock only supports groups=1 and base_width=64")

        if dilation > 1:

            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")

                                                                                          

        self.conv1 = conv3x3(inplanes, planes, stride)

        self.bn1 = norm_layer(planes)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(planes, planes)

        self.bn2 = norm_layer(planes)

        self.downsample = downsample

        self.stride = stride



    def forward(self, x):

        identity = x



        out = self.conv1(x)

        out = self.bn1(out)

        out = self.relu(out)



        out = self.conv2(out)

        out = self.bn2(out)



        if self.downsample is not None:

            identity = self.downsample(x)



        out += identity

        out = self.relu(out)



        return out





class Bottleneck(nn.Module):

                                                                                                 

                                                                                              

                                                                                                  

                                                                                  

                                                                                     



    expansion = 4



    def __init__(

        self,

        inplanes,

        planes,

        stride=1,

        downsample=None,

        groups=1,

        base_width=64,

        dilation=1,

        norm_layer=None,

    ):

        super().__init__()

        if norm_layer is None:

            norm_layer = nn.BatchNorm2d

        width = int(planes * (base_width / 64.0)) * groups

                                                                                          

        self.conv1 = conv1x1(inplanes, width)

        self.bn1 = norm_layer(width)

        self.conv2 = conv3x3(width, width, stride, groups, dilation)

        self.bn2 = norm_layer(width)

        self.conv3 = conv1x1(width, planes * self.expansion)

        self.bn3 = norm_layer(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)

        self.downsample = downsample

        self.stride = stride



    def forward(self, x):

        identity = x



        out = self.conv1(x)

        out = self.bn1(out)

        out = self.relu(out)



        out = self.conv2(out)

        out = self.bn2(out)

        out = self.relu(out)



        out = self.conv3(out)

        out = self.bn3(out)



        if self.downsample is not None:

            identity = self.downsample(x)



        out += identity

        out = self.relu(out)



        return out





class ResNet(nn.Module):

    def __init__(

        self,

        block,

        layers,

        num_classes=1000,

        zero_init_residual=False,

        groups=1,

        width_per_group=64,

        replace_stride_with_dilation=None,

        norm_layer=None,

    ):

        super().__init__()

        if norm_layer is None:

            norm_layer = nn.BatchNorm2d

        self._norm_layer = norm_layer



        self.inplanes = 64

        self.dilation = 1

        if replace_stride_with_dilation is None:

                                                                      

                                                               

            replace_stride_with_dilation = [False, False, False]

        if len(replace_stride_with_dilation) != 3:

            raise ValueError(

                "replace_stride_with_dilation should be None "

                f"or a 3-element tuple, got {replace_stride_with_dilation}"

            )

        self.groups = groups

        self.base_width = width_per_group

        self.conv1 = nn.Conv2d(

            3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False

        )

        self.bn1 = norm_layer(self.inplanes)

        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])

        self.layer2 = self._make_layer(

            block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0]

        )

        self.layer3 = self._make_layer(

            block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1]

        )

        self.layer4 = self._make_layer(

            block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2]

        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(512 * block.expansion, num_classes)



        for m in self.modules():

            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):

                nn.init.constant_(m.weight, 1)

                nn.init.constant_(m.bias, 0)



                                                              

                                                                                                          

                                                                                           

        if zero_init_residual:

            for m in self.modules():

                if isinstance(m, Bottleneck):

                    nn.init.constant_(m.bn3.weight, 0)

                elif isinstance(m, BasicBlock):

                    nn.init.constant_(m.bn2.weight, 0)



    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):

        norm_layer = self._norm_layer

        downsample = None

        previous_dilation = self.dilation

        if dilate:

            self.dilation *= stride

            stride = 1

        if stride != 1 or self.inplanes != planes * block.expansion:

            downsample = nn.Sequential(

                conv1x1(self.inplanes, planes * block.expansion, stride),

                norm_layer(planes * block.expansion),

            )



        layers = []

        layers.append(

            block(

                self.inplanes,

                planes,

                stride,

                downsample,

                self.groups,

                self.base_width,

                previous_dilation,

                norm_layer,

            )

        )

        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):

            layers.append(

                block(

                    self.inplanes,

                    planes,

                    groups=self.groups,

                    base_width=self.base_width,

                    dilation=self.dilation,

                    norm_layer=norm_layer,

                )

            )



        return nn.Sequential(*layers)



    def _forward_impl(self, x):

                                        

        x = self.conv1(x)

        x = self.bn1(x)

        x = self.relu(x)

        x = self.maxpool(x)



        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.layer4(x)



        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)



        return x



    def forward(self, x):

        return self._forward_impl(x)





def _resnet(arch, block, layers, pretrained, progress, **kwargs):

    model = ResNet(block, layers, **kwargs)

                    

                                                                 

                                                                  

                                           

    return model





def resnet18(pretrained=False, progress=True, **kwargs):

    

    return _resnet("resnet18", BasicBlock, [2, 2, 2, 2], pretrained, progress, **kwargs)





def resnet50(pretrained=False, progress=True, **kwargs):

    

    return _resnet("resnet50", Bottleneck, [3, 4, 6, 3], pretrained, progress, **kwargs)





class IntermediateLayerGetter(nn.ModuleDict):

    



    _version = 2

    __annotations__ = {

        "return_layers": Dict[str, str],

    }



    def __init__(self, model, return_layers):

        if not set(return_layers).issubset(

            [name for name, _ in model.named_children()]

        ):

            raise ValueError("return_layers are not present in model")

        orig_return_layers = return_layers

        return_layers = {str(k): str(v) for k, v in return_layers.items()}

        layers = OrderedDict()

        for name, module in model.named_children():

            layers[name] = module

            if name in return_layers:

                del return_layers[name]

            if not return_layers:

                break



        super().__init__(layers)

        self.return_layers = orig_return_layers



    def forward(self, x):

        out = OrderedDict()

        for name, module in self.items():

            x = module(x)

            if name in self.return_layers:

                out_name = self.return_layers[name]

                out[out_name] = x

        return out





class _SimpleSegmentationModel(nn.Module):

    __constants__ = ["aux_classifier"]



    def __init__(self, backbone, classifier, aux_classifier=None):

        super().__init__()

        self.backbone = backbone

        self.classifier = classifier

        self.aux_classifier = aux_classifier



    def forward(self, x):

        input_shape = x.shape[-2:]

                                                 

        features = self.backbone(x)



        result = OrderedDict()

        x = features["out"]

        x = self.classifier(x)

        x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)

        result["out"] = x



        if self.aux_classifier is not None:

            x = features["aux"]

            x = self.aux_classifier(x)

            x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)

            result["aux"] = x



        return result





class FCN(_SimpleSegmentationModel):

    





class FCNHead(nn.Sequential):

    def __init__(self, in_channels, channels):

        inter_channels = in_channels // 4

        layers = [

            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),

            nn.BatchNorm2d(inter_channels),

            nn.ReLU(),

            nn.Dropout(0.1),

            nn.Conv2d(inter_channels, channels, 1),

        ]



        super().__init__(*layers)





def _segm_resnet(name, backbone_name, num_classes, aux, pretrained_backbone=True):

                                                

                                         

                                                           

                         

    assert backbone_name == "resnet50"

    backbone = resnet50(

        pretrained=pretrained_backbone, replace_stride_with_dilation=[False, True, True]

    )



    return_layers = {"layer4": "out"}

    if aux:

        return_layers["layer3"] = "aux"

    backbone = IntermediateLayerGetter(backbone, return_layers=return_layers)



    aux_classifier = None

    if aux:

        inplanes = 1024

        aux_classifier = FCNHead(inplanes, num_classes)



    model_map = {

                                                           

        "fcn": (FCNHead, FCN),

    }

    inplanes = 2048

    classifier = model_map[name][0](inplanes, num_classes)

    base_model = model_map[name][1]



    model = base_model(backbone, classifier, aux_classifier)

    return model





def _load_model(

    arch_type, backbone, pretrained, progress, num_classes, aux_loss, **kwargs

):

    if pretrained:

        aux_loss = True

    model = _segm_resnet(arch_type, backbone, num_classes, aux_loss, **kwargs)

                    

                                                     

                                      

                               

                                                                                                

               

                                                                                 

                                               

    return model





def fcn_resnet50(

    pretrained=False, progress=True, num_classes=21, aux_loss=None, **kwargs

):

    

    return _load_model(

        "fcn", "resnet50", pretrained, progress, num_classes, aux_loss, **kwargs

    )





                                                                                

class DETR(nn.Module):

    



    def __init__(

        self,

        num_classes,

        hidden_dim=256,

        nheads=8,

        num_encoder_layers=6,

        num_decoder_layers=6,

    ):

        super().__init__()



                                   

        self.backbone = resnet50()

        del self.backbone.fc



                                 

        self.conv = nn.Conv2d(2048, hidden_dim, 1)



                                              

        self.transformer = nn.Transformer(

            hidden_dim, nheads, num_encoder_layers, num_decoder_layers

        )



                                                                          

                                                                     

        self.linear_class = nn.Linear(hidden_dim, num_classes + 1)

        self.linear_bbox = nn.Linear(hidden_dim, 4)



                                                      

        self.query_pos = nn.Parameter(torch.rand(100, hidden_dim))



                                      

                                                                     

        self.row_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))

        self.col_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))



    def forward(self, inputs):

                                                                 

        x = self.backbone.conv1(inputs)

        x = self.backbone.bn1(x)

        x = self.backbone.relu(x)

        x = self.backbone.maxpool(x)



        x = self.backbone.layer1(x)

        x = self.backbone.layer2(x)

        x = self.backbone.layer3(x)

        x = self.backbone.layer4(x)



                                                                     

        h = self.conv(x)



                                        

        H, W = h.shape[-2:]

        pos = (

            torch.cat(

                [

                    self.col_embed[:W].unsqueeze(0).repeat(H, 1, 1),

                    self.row_embed[:H].unsqueeze(1).repeat(1, W, 1),

                ],

                dim=-1,

            )

            .flatten(0, 1)

            .unsqueeze(1)

        )



                                           

                                                                                          

        f = pos + 0.1 * h.flatten(2).permute(2, 0, 1)

        s = self.query_pos.unsqueeze(1)

        s = s.expand(s.size(0), inputs.size(0), s.size(2))

        h = self.transformer(f, s).transpose(0, 1)



                                                                                

        return {

            "pred_logits": self.linear_class(h),

            "pred_boxes": self.linear_bbox(h).sigmoid(),

        }





def generalized_box_iou(boxes1, boxes2):

    

                                              

                          

    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()

    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()

    iou, union = box_iou(boxes1, boxes2)



    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])

    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])



    wh = (rb - lt).clamp(min=0)           

    area = wh[:, :, 0] * wh[:, :, 1]



    return iou - (area - union) / area





def box_cxcywh_to_xyxy(x):

    x_c, y_c, w, h = x.unbind(-1)

    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]

    return torch.stack(b, dim=-1)





def box_area(boxes):

    

    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])





                                                    

def box_iou(boxes1, boxes2):

    area1 = box_area(boxes1)

    area2 = box_area(boxes2)



    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])           

    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])           



    wh = (rb - lt).clamp(min=0)           

    inter = wh[:, :, 0] * wh[:, :, 1]         



    union = area1[:, None] + area2 - inter



    iou = inter / union

    return iou, union





def is_dist_avail_and_initialized():

    return False





def get_world_size():

    if not is_dist_avail_and_initialized():

        return 1





@torch.no_grad()

def accuracy(output, target, topk=(1,)):

    

    if target.numel() == 0:

        return [torch.zeros([], device=output.device)]

    maxk = max(topk)

    batch_size = target.size(0)



    _, pred = output.topk(maxk, 1, True, True)

    pred = pred.t()

    correct = pred.eq(target.view(1, -1).expand_as(pred))



    res = []

    for k in topk:

        correct_k = correct[:k].view(-1).float().sum(0)

        res.append(correct_k.mul_(100.0 / batch_size))

    return res





class SetCriterion(nn.Module):

    



    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses):

        

        super().__init__()

        self.num_classes = num_classes

        self.matcher = matcher

        self.weight_dict = weight_dict

        self.eos_coef = eos_coef

        self.losses = losses

        empty_weight = torch.ones(self.num_classes + 1)

        empty_weight[-1] = self.eos_coef

        self.register_buffer("empty_weight", empty_weight)



    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):

        

        assert "pred_logits" in outputs

        src_logits = outputs["pred_logits"]



        idx = self._get_src_permutation_idx(indices)

        target_classes_o = torch.cat(

            [t["labels"][J] for t, (_, J) in zip(targets, indices)]

        )

        target_classes = torch.full(

            src_logits.shape[:2],

            self.num_classes,

            dtype=torch.int64,

            device=src_logits.device,

        )

        target_classes[idx] = target_classes_o



        loss_ce = F.cross_entropy(

            src_logits.transpose(1, 2), target_classes, self.empty_weight

        )

        losses = {"loss_ce": loss_ce}



        if log:

                                                                                       

            losses["class_error"] = 100 - accuracy(src_logits[idx], target_classes_o)[0]

        return losses



    @torch.no_grad()

    def loss_cardinality(self, outputs, targets, indices, num_boxes):

        

        pred_logits = outputs["pred_logits"]

        device = pred_logits.device

        tgt_lengths = torch.as_tensor(

            [len(v["labels"]) for v in targets], device=device

        )

                                                                                            

        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)

        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())

        losses = {"cardinality_error": card_err}

        return losses



    def loss_boxes(self, outputs, targets, indices, num_boxes):

        

        assert "pred_boxes" in outputs

        idx = self._get_src_permutation_idx(indices)

        src_boxes = outputs["pred_boxes"][idx]

        target_boxes = torch.cat(

            [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0

        )



        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")



        losses = {}

        losses["loss_bbox"] = loss_bbox.sum() / num_boxes



        loss_giou = 1 - torch.diag(

            generalized_box_iou(

                box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes)

            )

        )

        losses["loss_giou"] = loss_giou.sum() / num_boxes

        return losses



    def loss_masks(self, outputs, targets, indices, num_boxes):

        

        assert "pred_masks" in outputs



        src_idx = self._get_src_permutation_idx(indices)

        tgt_idx = self._get_tgt_permutation_idx(indices)



        src_masks = outputs["pred_masks"]



                                                                     

        target_masks, valid = nested_tensor_from_tensor_list(              

            [t["masks"] for t in targets]

        ).decompose()

        target_masks = target_masks.to(src_masks)



        src_masks = src_masks[src_idx]

                                                 

        src_masks = interpolate(              

            src_masks[:, None],

            size=target_masks.shape[-2:],

            mode="bilinear",

            align_corners=False,

        )

        src_masks = src_masks[:, 0].flatten(1)



        target_masks = target_masks[tgt_idx].flatten(1)



        losses = {

            "loss_mask": sigmoid_focal_loss(              

                src_masks, target_masks, num_boxes

            ),              

            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),              

        }

        return losses



    def _get_src_permutation_idx(self, indices):

                                               

        batch_idx = torch.cat(

            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]

        )

        src_idx = torch.cat([src for (src, _) in indices])

        return batch_idx, src_idx



    def _get_tgt_permutation_idx(self, indices):

                                           

        batch_idx = torch.cat(

            [torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]

        )

        tgt_idx = torch.cat([tgt for (_, tgt) in indices])

        return batch_idx, tgt_idx



    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):

        loss_map = {

            "labels": self.loss_labels,

            "cardinality": self.loss_cardinality,

            "boxes": self.loss_boxes,

            "masks": self.loss_masks,

        }

        assert loss in loss_map, f"do you really want to compute {loss} loss?"

        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)



    def forward(self, outputs, targets):

        

        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}



                                                                                     

        indices = self.matcher(outputs_without_aux, targets)



                                                                                                 

        num_boxes = sum(len(t["labels"]) for t in targets)

        num_boxes = torch.as_tensor(

            [num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device

        )

        if is_dist_avail_and_initialized():

            torch.distributed.all_reduce(num_boxes)

        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()



                                          

        losses = {}

        for loss in self.losses:

            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))



                                                                                                         

        if "aux_outputs" in outputs:

            for i, aux_outputs in enumerate(outputs["aux_outputs"]):

                indices = self.matcher(aux_outputs, targets)

                for loss in self.losses:

                    if loss == "masks":

                                                                                              

                        continue

                    kwargs = {}

                    if loss == "labels":

                                                                    

                        kwargs = {"log": False}

                    l_dict = self.get_loss(

                        loss, aux_outputs, targets, indices, num_boxes, **kwargs

                    )

                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}

                    losses.update(l_dict)



        return losses





class HungarianMatcher(nn.Module):

    



    def __init__(

        self, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1

    ):

        

        super().__init__()

        self.cost_class = cost_class

        self.cost_bbox = cost_bbox

        self.cost_giou = cost_giou

        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, (

            "all costs can't be 0"

        )



    @torch.no_grad()

    def forward(self, outputs, targets):

        

        bs, num_queries = outputs["pred_logits"].shape[:2]



                                                            

        out_prob = (

            outputs["pred_logits"].flatten(0, 1).softmax(-1)

        )                                           

        out_bbox = outputs["pred_boxes"].flatten(0, 1)                                 



                                                 

        tgt_ids = torch.cat([v["labels"] for v in targets])

        tgt_bbox = torch.cat([v["boxes"] for v in targets])



                                                                                      

                                                        

                                                                                  

        cost_class = -out_prob[:, tgt_ids]



                                           

        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)



                                             

        cost_giou = -generalized_box_iou(

            box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox)

        )



                           

        C = (

            self.cost_bbox * cost_bbox

            + self.cost_class * cost_class

            + self.cost_giou * cost_giou

        )

        C = C.view(bs, num_queries, -1).cpu()



        sizes = [len(v["boxes"]) for v in targets]

        if not scipy_available:

            raise RuntimeError(

                "The 'detr' model requires scipy to run. Please make sure you have it installed"

                " if you enable the 'detr' model."

            )

        indices = [

            linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))

        ]

        return [

            (

                torch.as_tensor(i, dtype=torch.int64),

                torch.as_tensor(j, dtype=torch.int64),

            )

            for i, j in indices

        ]

