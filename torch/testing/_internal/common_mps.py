import unittest

from collections.abc import Sequence

from typing import Optional



import torch



from .common_utils import MACOS_VERSION

from .opinfo.core import DecorateInfo, OpInfo





if torch.backends.mps.is_available():



    def mps_ops_modifier(

        ops: Sequence[OpInfo],

        device_type: str = "mps",

        xfail_exclusion: Optional[list[str]] = None,

        sparse: bool = False,

    ) -> Sequence[OpInfo]:

        if xfail_exclusion is None:

            xfail_exclusion = []



                               

        SUPPORTED_COMPLEX_OPS = {

            "__radd__",

            "__rmul__",

            "__rsub__",

            "__getitem__",

            "_unsafe_masked_index",

            "_unsafe_masked_index_put_accumulate",

            "abs",

            "add",

            "alias_copy",

            "argwhere",

            "atleast_1d",

            "atleast_2d",

            "atleast_3d",

            "as_strided",

            "as_strided_copy",

            "as_strided_scatter",

            "asin",

            "acos",

            "atan",

            "broadcast_tensors",

            "broadcast_to",

            "chalf",

            "cfloat",

            "chunk",

            "clone",

            "conj",

            "conj_physical",

            "contiguous",

            "cos",

            "cosh",

            "diag",

            "diag_embed",

            "diagflat",

            "diagonal",

            "diagonal_copy",

            "diagonal_scatter",

            "divno_rounding_mode",

            "dsplit",

            "empty",

            "empty_permuted",

            "empty_strided",

            "exp",

            "expm1",

            "exp2",

            "expand",

            "expand_as",

            "expand_copy",

            "flatten",

            "fill",

            "full",

            "full_like",

            "H",

            "hsplit",

            "imag",

            "index_add",

            "index_copy",

            "index_select",

            "index_put",

            "isfinite",

            "isinf",

            "isreal",

            "item",

            "kron",

            "linalg.diagonal",

            "linalg.svd",

            "log10",

            "log1p",

            "log2",

            "log",

            "mH",

            "mT",

            "masked_fill",

            "masked_scatter",

            "masked_select",

            "meshgridlist_of_tensors",

            "meshgridvariadic_tensors",

            "movedim",

            "mul",

            "narrow",

            "narrow_copy",

            "neg",

            "new_full",

            "new_ones",

            "new_zeros",

            "nn.functional.conv1d",

            "nn.functional.conv2d",

            "nn.functional.conv_transpose1d",

            "nn.functional.conv_transpose2d",

            "nn.functional.conv_transpose3d",

            "nn.functional.feature_alpha_dropoutwithout_train",

            "nn.functional.padcircular",

            "nn.functional.softsign",

            "nn.functional.tanhshrink",

            "nn.functional.unfold",

            "nonzero",

            "ones",

            "ones_like",

            "outer",

            "permute",

            "permute_copy",

            "positive",

            "randn",

            "ravel",

            "real",

            "repeat_interleave",

            "reshape_as",

            "reshape",

            "resolve_conj",

            "resolve_neg",

            "rsqrt",

            "rsub",

            "scalar_tensor",

            "select",

            "sgn",

            "sigmoid",

            "sin",

            "sinc",

            "sinh",

            "slice",

            "special.spherical_bessel_j0",

            "special.entr",

            "special.xlog1py",

            "special.zeta",

            "split",

            "split_with_sizes",

            "split_with_sizes_copy",

            "splitlist_args",

            "sqrt",

            "squeeze",

            "squeeze_copy",

            "squeezemultiple",

            "sub",

            "svd",

            "t",

            "t_copy",

            "tanh",

            "tan",

            "tensor_split",

            "transpose",

            "transpose_copy",

            "tril",

            "triu",

            "true_divide",

            "T",

            "unbind",

            "unbind_copy",

            "unflatten",

            "unfold",

            "unfold_copy",

            "unsafe_chunk",

            "unsafe_split",

            "unsqueeze",

            "unsqueeze_copy",

            "view_as",

            "view_as_real",

            "view",

            "view_copy",

            "vsplit",

            "zero_",

            "zeros",

            "zeros_like",

            "__rdiv__",

            "__rmatmul__",

            "_chunk_cat",

            "acosh",

            "all",

            "allclose",

            "angle",

            "any",

            "addcdiv",

            "addcmul",

            "addmmdecomposed",

            "addmv",

            "atanh",

            "bfloat16",

            "bmm",

            "bool",

            "cartesian_prod",

            "cat",

            "char",

            "column_stack",

            "combinations",

            "corrcoef",

            "constant_pad_nd",

            "cov",

            "count_nonzero",

            "diff",

            "div",

            "dot",

            "dstack",

            "einsum",

            "eq",

            "equal",

            "eye",

            "fft.fft",

            "fft.fft2",

            "fft.fftn",

            "fft.fftshift",

            "fft.ifft",

            "fft.ifft2",

            "fft.ifftn",

            "fft.ifftshift",

            "fft.irfftn",

            "fft.irfft2",

            "fft.irfft",

            "fft.hfftn",

            "fft.hfft2",

            "fft.hfft",

            "flip",

            "fliplr",

            "flipud",

            "float",

            "gradient",

            "half",

            "hstack",

            "inner",

            "int",

            "isclose",

            "isnan",

            "ldexp",

            "lerp",

            "linalg.multi_dot",

            "linalg.pinv",

            "linspace",

            "linspacetensor_overload",

            "logical_and",

            "logical_not",

            "logical_or",

            "logical_xor",

            "logsumexp",

            "long",

            "masked.mean",

            "masked.prod",

            "masked.std",

            "masked.sum",

            "masked.var",

            "masked.logsumexp",

            "matmul",

            "mean",

            "mm",

            "mv",

            "ne",

            "nn.functional.padconstant",

            "nn.functional.padreflect",

            "nn.functional.padreplicate",

            "nn.functional.pixel_shuffle",

            "nn.functional.pixel_unshuffle",

            "nn.functional.rms_norm",

            "pinverse",

            "prod",

            "reciprocal",

            "roll",

            "rot90",

            "short",

            "square",

            "stack",

            "stft",

            "sum",

            "sum_to_size",

            "tensordot",

            "trace",

            "trapz",

            "trapezoid",

            "vstack",

            "where",

            "byte",

        }



        MACOS_BEFORE_14_4_XFAILLIST = {

                                                                  

            "fft.hfft2": [torch.complex64],

        }



                                            

        UNIMPLEMENTED_XFAILLIST: dict[str, Optional[list]] = {

                                                                      

            "logspace": None,

            "logspacetensor_overload": None,

            "linalg.eig": None,

            "linalg.eigvals": None,

            "put": None,

            "cauchy_": None,

            "cauchy": None,

            "cholesky_inverse": None,

            "cholesky_solve": None,

            "frexp": None,

            "gcd": None,

            "geqrf": None,

            "nn.functional.grid_sample": None,                                   

            "hash_tensor": None,

            "heaviside": None,

            "igamma": None,

            "igammac": None,

            "index_reduceprod": None,

            "index_reducemean": None,

            "index_reduceamax": None,

            "index_reduceamin": None,

                               

            "lcm": None,

            "linalg.cond": None,

            "linalg.eigh": None,

            "linalg.eigvalsh": None,

            "linalg.householder_product": None,

            "linalg.ldl_factor": None,

            "linalg.ldl_factor_ex": None,

            "linalg.ldl_solve": None,

            "linalg.lstsq": None,

            "linalg.lstsqgrad_oriented": None,

            "linalg.lu": None,

            "linalg.lu_solve": None,

            "linalg.matrix_norm": [torch.float32],

            "linalg.norm": [torch.float32],

            "linalg.normsubgradients_at_zero": [torch.float32],

            "linalg.qr": None,

            "linalg.svdvals": None,

            "linalg.vecdot": None,

            "lu_solve": None,

            "masked.median": None,

            "matrix_exp": None,

            "mode": None,

            "native_dropout_backward": None,

            "normnuc": None,

            "nn.functional.fractional_max_pool2d": None,

            "nn.functional.fractional_max_pool3d": None,

            "nn.functional.adaptive_avg_pool3d": None,

            "nn.functional.adaptive_max_pool3d": None,

            "nn.functional.interpolatearea": None,

            "nn.functional.interpolatebicubic": [torch.uint8],

            "nn.functional.ctc_loss": None,

            "nn.functional.embedding_bag": None,

            "nn.functional.multi_margin_loss": None,

            "nn.functional.multilabel_margin_loss": None,

            "nn.functional.pdist": None,

            "nn.functional.rrelu": None,

            "nn.functional.norm": None,

            "ormqr": None,

            "pca_lowrank": None,

            "qr": None,

            "scatter_reduceamax": [torch.int32, torch.int64]

            if MACOS_VERSION < 15.0

            else [torch.int64],

            "scatter_reduceamin": [torch.int32, torch.int64]

            if MACOS_VERSION < 15.0

            else [torch.int64],

            "segment_reduce": None,

            "_segment.reduce": None,

            "segment.reduce": None,

            "segment_reduce_offsets": None,

            "_segment_reduce_offsets": None,

            "_segment_reduce_lengths": None,

            "_segment_reducelengths": None,

            "_segment_reduceoffsets": None,

            "sparse.mm": None,

            "sparse.sampled_addmm": None,

            "sparse.mmreduce": None,

            "special.airy_ai": None,

            "special.erfcx": None,

            "special.laguerre_polynomial_l": None,

            "special.legendre_polynomial_p": None,

            "special.log_ndtr": None,

            "special.ndtri": None,

            "svd_lowrank": None,

            "symeig": None,

            "take": None,

            "to": None,

            "to_sparse": None,

            "unique": None,

            "vdot": None,

            "segment_reduce_": None,

            "_upsample_bilinear2d_aa": [torch.uint8],                         

            "_upsample_bicubic2d_aa": [torch.uint8],                         

            "geometric": None,

            "geometric_": None,

            "log_normal_": None,

            "log_normal": None,

            "cdouble": None,

            "double": None,

            "nn.functional.softminwith_dtype": None,

            "log_softmaxwith_dtype": None,

            "softmaxwith_dtype": None,

            "float_power": None,

            "linalg.matrix_rankhermitian": None,

            "linalg.pinvhermitian": None,

            "nonzero_static": None,

                                                                

            "nn.functional.adaptive_avg_pool1d": None,

            "nn.functional.adaptive_avg_pool2d": None,

                                                                    

            "nn.functional.conv1d": [torch.int64],

            "nn.functional.conv2d": [torch.int64],

            "nn.functional.conv3d": [torch.int64],

            "nn.functional.conv_transpose1d": [torch.int64],

            "nn.functional.conv_transpose2d": [torch.int64, torch.bfloat16],

            "nn.functional.conv_transpose3d": [

                torch.int64,

                torch.bfloat16,

                torch.float16,

            ],

                                

            "histc": [torch.float16, torch.bfloat16],

                                                             

            "nn.functional.linear": [

                torch.int16,

                torch.int32,

                torch.int64,

                torch.uint8,

                torch.int8,

            ],

            "addbmm": [torch.int16, torch.int32, torch.int64, torch.uint8, torch.int8],

            "baddbmm": [torch.int16, torch.int32, torch.int64, torch.uint8, torch.int8],

            "mat": [torch.int16, torch.int32, torch.int64, torch.uint8, torch.int8],

                                               

            "bincount": [

                torch.int16,

                torch.int32,

                torch.int64,

                torch.uint8,

                torch.int8,

            ],

        }

        UNIMPLEMENTED_XFAILLIST_SPARSE: dict[str, Optional[list]] = {

            "logspace": None,

            "logspacetensor_overload": None,

            "linalg.eig": None,

            "linalg.eigvals": None,

            "put": None,

            "deg2rad": None,

            "erf": None,

            "expm1": None,

            "floor": None,

            "frac": None,

            "isneginf": None,

            "isposinf": None,

            "log1p": None,

            "nan_to_num": None,

            "neg": None,

            "rad2deg": None,

            "round": None,

            "sgn": None,

            "sign": None,

            "signbit": None,

            "sin": None,

            "sinh": None,

            "sqrt": None,

            "tan": None,

            "tanh": None,

            "asinh": None,

            "asin": None,

            "isnan": None,

            "isinf": None,

            "atan": None,

            "atanh": None,

            "ceil": None,

            "relu": None,

            "nn.functional.relu": None,

        }



        if MACOS_VERSION < 15.0:

            UNIMPLEMENTED_XFAILLIST.update(

                {

                    "quantile": None,

                    "nanquantile": None,

                }

            )

        if sparse:

            UNIMPLEMENTED_XFAILLIST.update(UNIMPLEMENTED_XFAILLIST_SPARSE)



        UNDEFINED_XFAILLIST: dict[str, Optional[list]] = {

                              

                                               

            "topk": [

                torch.int16,

                torch.int32,

                torch.int64,

                torch.uint8,

                torch.int8,

            ],

                                                                    

                                                             

            "multinomial": [

                torch.float16,

                torch.float32,

                torch.bfloat16,

            ],                  

            "uniform": [torch.float16, torch.float32, torch.bfloat16],

            "rand_like": [torch.float16, torch.float32, torch.bfloat16],

            "randint": None,

            "randint_like": None,

            "randn": None,

            "randn_like": None,

            "bernoulli": [torch.float16, torch.float32, torch.bfloat16],

            "exponential": [torch.float16, torch.float32, torch.bfloat16],

            "nn.functional.feature_alpha_dropoutwith_train": [

                torch.float16,

                torch.float32,

                torch.bfloat16,

            ],

            "normal": [torch.float16, torch.float32, torch.bfloat16],

            "normalin_place": [torch.float16, torch.float32, torch.bfloat16],

            "normalnumber_mean": [torch.float16, torch.float32, torch.bfloat16],

            "nn.functional.alpha_dropout": [

                torch.float16,

                torch.float32,

                torch.bfloat16,

            ],

            "nn.functional.dropout": [torch.float16, torch.float32, torch.bfloat16],

            "nn.functional.dropout2d": [torch.float16, torch.float32, torch.bfloat16],

            "nn.functional.dropout3d": [torch.float16, torch.float32, torch.bfloat16],

                                                                  

            "nn.functional.multi_head_attention_forward": [

                torch.float32,

                torch.float16,

                torch.bfloat16,

            ],

                                                           

            "__rpow__": [torch.int8, torch.int16, torch.int32, torch.int64],

            "resize_": [torch.float16, torch.float32, torch.bfloat16],

            "resize_as_": [torch.float16, torch.float32, torch.bfloat16],

                         

            "addr": [

                torch.bool,

                torch.int16,

                torch.int32,

                torch.int64,

                torch.uint8,

                torch.int8,

            ],                                               

            "as_stridedpartial_views": None,                                         

                            

                         

                                                  

                                                                                                       

                                                                                          

                                                   

                                                  

                                                                                                       

                                                                                          

            "nn.functional.scaled_dot_product_attention": [

                torch.float32,

                torch.float16,

                torch.bfloat16,

            ],

        }



        ON_MPS_XFAILLIST: dict[str, Optional[list]] = {

                                                                                           

                                                                                                     

            "linalg.matrix_rank": None,

                                                                                                

            "arange": [torch.uint8],

                                                                              

            "grid_sampler_2d": [

                torch.float32,

                torch.float16,

                torch.bfloat16,

            ],                                   

                                                     

                                                                                    

                                                                 

                                                                

                                                                         

                                                                                             

                                                                                               

                                                             

                                                                                                         

            "argsort": [

                torch.float16,

                torch.int8,

                torch.uint8,

                torch.bool,

                torch.bfloat16,

            ],

                                                                                                                      

                                                            

                                                                                      

            "sort": [

                torch.int8,

                torch.uint8,

                torch.bool,

                torch.float16,

                torch.bfloat16,

            ],

        }



        EMPTY_OPS_SKIPLIST = {

                                                                              

                                                          

                                                                  

            "new_empty": None,

            "new_empty_strided": None,

            "empty_strided": None,

                                                                              

                                                 

                                                                     

            "empty": None,

            "empty_like": None,

            "empty_permuted": None,

        }



        SKIPLIST = {

                         

                                                                                                         

            "nn.functional.conv3d": None,

                                                                                

                                                                       

                                                                

            "grid_sampler_3d": [torch.float16, torch.bfloat16],

        }

        SKIPLIST_SPARSE = {

                                                                                                      

                                                                                        

            "positive": [torch.complex128],

        }



        def addDecorator(op: OpInfo, d: DecorateInfo) -> None:

            if device_type is not None:

                d.device_type = device_type



            op.decorators = op.decorators + (d,)



        for op in ops:

            key = op.name + op.variant_test_name

            addDecorator(

                op,

                DecorateInfo(

                    unittest.expectedFailure,

                    dtypes=[

                        torch.double,

                        torch.cdouble,

                    ],

                ),

            )

            if sparse and op.name in SKIPLIST_SPARSE:

                addDecorator(

                    op,

                    DecorateInfo(

                        unittest.skip(

                            "Skipped due to MPS not supporting complex128 tensors"

                        ),

                        dtypes=[

                            torch.complex128,

                        ],

                    ),

                )

            if key in EMPTY_OPS_SKIPLIST:

                addDecorator(

                    op,

                    DecorateInfo(

                        unittest.skip("Skipping empty ops."),

                        dtypes=EMPTY_OPS_SKIPLIST[key],

                    ),

                )

            if key in SKIPLIST:

                addDecorator(

                    op, DecorateInfo(unittest.skip("Skipped!"), dtypes=SKIPLIST[key])

                )

            for xfaillist in [

                UNIMPLEMENTED_XFAILLIST,

                UNDEFINED_XFAILLIST,

                ON_MPS_XFAILLIST,

            ]:

                if key in xfaillist and key not in xfail_exclusion:

                    addDecorator(

                        op,

                        DecorateInfo(unittest.expectedFailure, dtypes=xfaillist[key]),

                    )



            if (

                key in MACOS_BEFORE_14_4_XFAILLIST

                and key not in xfail_exclusion

                and (MACOS_VERSION < 14.4)

            ):

                addDecorator(

                    op,

                    DecorateInfo(

                        unittest.expectedFailure,

                        dtypes=MACOS_BEFORE_14_4_XFAILLIST[key],

                    ),

                )



                                                                          

            if key not in SUPPORTED_COMPLEX_OPS:

                addDecorator(

                    op,

                    DecorateInfo(

                        unittest.expectedFailure,

                        dtypes=[torch.complex32, torch.complex64],

                    ),

                )



        return ops



    def mps_ops_grad_modifier(ops: Sequence[OpInfo]) -> Sequence[OpInfo]:

        XFAILLIST_GRAD = {

                               

            "_segment_reduce": [torch.float16, torch.float32],

            "_chunk_cat": [torch.float16, torch.float32],

            "_upsample_bilinear2d_aa": None,                                                                  

            "_upsample_bicubic2d_aa": None,                                                                  

            "sparse.mmreduce": [torch.float32],                     

            "unique_consecutive": [torch.float16, torch.float32],

            "scalar_tensor": [torch.float16, torch.float32],

            "cdist": [torch.float32],

            "masked.scatter": [torch.float16, torch.float32],

            "grid_sampler_3d": None,

            "index_fill": [torch.float16, torch.float32],                            

            "linalg.solve": [torch.float16, torch.float32],                             

            "linalg.solve_ex": [

                torch.float16,

                torch.float32,

            ],                             

            "linalg.tensorsolve": [

                torch.float16,

                torch.float32,

            ],                             

            "linalg.det": [torch.float16, torch.float32],                              

            "linalg.slogdet": [

                torch.float16,

                torch.float32,

            ],                              

            "logdet": [torch.float16, torch.float32],                              

            "aminmax": [torch.float32, torch.float16],

            "special.i1": [torch.float16],                                            

            "special.i1e": [torch.float16],                                             

                                

            "atanh": [torch.float32],

                                                                                               

                                                                                                                     

                                                                                                                                   

                                                        

            "msort": [torch.float16],

                           

            "exponential": [torch.float16, torch.float32],

                        

                                                    

            "special.zeta": None,

                                                                      

            "nextafter": None,

                                                                         

            "floor_divide": [torch.float16, torch.float32],

                                                                        

            "narrow_copy": [torch.float16, torch.float32],

                                                                                      

            "histogramdd": [torch.float16, torch.float32],

                                                               

            "histogram": [torch.float16, torch.float32],

                                           

            "allclose": [torch.float16, torch.float32],

            "equal": [torch.float16, torch.float32],

                                            

            "item": [torch.float16, torch.float32],

                                                                     

            "nn.functional.smooth_l1_loss": [torch.float16],

                                                       

            "randn": [torch.float16, torch.float32],

            "signal.windows.bartlett": [torch.float32],

            "signal.windows.blackman": [torch.float32],

            "signal.windows.cosine": [torch.float32],

            "signal.windows.exponential": [torch.float32],

            "signal.windows.gaussian": [torch.float32],

            "signal.windows.general_cosine": [torch.float32],

            "signal.windows.general_hamming": [torch.float32],

            "signal.windows.hamming": [torch.float32],

            "signal.windows.hann": [torch.float32],

            "signal.windows.kaiser": [torch.float32],

            "signal.windows.nuttall": [torch.float32],

            "eye": [torch.float16, torch.float32],

                                               

            "topk": [torch.float16],

        }



        SKIPLIST_GRAD = {

            "nn.functional.pairwise_distance": [torch.float16],

                                                                  

            "nn.functional.conv1d": [torch.float16],

            "nn.functional.conv2d": [torch.float16],

            "nn.functional.conv3d": [torch.float16],

            "nn.functional.conv_transpose1d": [torch.float16],

            "nn.functional.conv_transpose2d": [torch.float16],

            "nn.functional.conv_transpose3d": [torch.float16],

        }



        ON_MPS_XFAILLIST = {

                                                                                           

                                                                                                     

            "linalg.matrix_rank": None,

                                                                 

            "nn.functional.conv3d": [torch.float32],

        }



        def addDecorator(op: OpInfo, d: DecorateInfo) -> None:

            op.decorators = op.decorators + (d,)



        for op in ops:

            key = op.name + op.variant_test_name

            if key in XFAILLIST_GRAD:

                addDecorator(

                    op,

                    DecorateInfo(unittest.expectedFailure, dtypes=XFAILLIST_GRAD[key]),

                )



            if key in SKIPLIST_GRAD:

                addDecorator(op, DecorateInfo(unittest.skip, dtypes=SKIPLIST_GRAD[key]))



            if key in ON_MPS_XFAILLIST:

                addDecorator(

                    op,

                    DecorateInfo(

                        unittest.expectedFailure, dtypes=ON_MPS_XFAILLIST[key]

                    ),

                )



        return ops



    def mps_ops_error_inputs_modifier(ops: Sequence[OpInfo]) -> Sequence[OpInfo]:

                                                           

        XFAILLIST = {

                                       

            "__rmod__",

            "__rsub__",

            "__rpow__",

            "bernoulli",

            "clamp_max",

            "clamp_min",

            "masked_scatter",

                                       

            "multinomial",

            "nn.functional.conv1d",

            "nn.functional.conv2d",

            "nn.functional.conv3d",

            "gather",

            "scatter",

            "scatter_add",

                                                         

            "amax",

            "amin",

            "aminmax",

                                       

            "index_select",

        }



        def addDecorator(op: OpInfo, d: DecorateInfo) -> None:

            op.decorators = op.decorators + (d,)



        for op in ops:

            key = op.name + op.variant_test_name

            if key in XFAILLIST:

                addDecorator(op, DecorateInfo(unittest.expectedFailure))



        return ops

else:



    def mps_ops_modifier(

        ops: Sequence[OpInfo],

        device_type: str = "mps",

        xfail_exclusion: Optional[list[str]] = None,

        sparse: bool = False,

    ) -> Sequence[OpInfo]:

        return ops

