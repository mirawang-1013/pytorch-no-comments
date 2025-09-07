



import concurrent.futures

import glob

import multiprocessing as mp

import os

import shutil

import warnings

from typing import Optional



import torch





__all__ = [

    "enable",

    "is_enabled",

    "tuning_enable",

    "tuning_is_enabled",

    "record_untuned_enable",

    "record_untuned_is_enabled",

    "set_max_tuning_duration",

    "get_max_tuning_duration",

    "set_max_tuning_iterations",

    "get_max_tuning_iterations",

    "set_filename",

    "get_filename",

    "get_results",

    "get_validators",

    "write_file_on_exit",

    "write_file",

    "read_file",

    "tune_gemm_in_file",

    "mgpu_tune_gemm_in_file",

    "set_rotating_buffer_size",

    "get_rotating_buffer_size",

]





def enable(val: bool = True) -> None:

    

    torch._C._cuda_tunableop_enable(val)                              





def is_enabled() -> bool:

    

    return torch._C._cuda_tunableop_is_enabled()                              





def tuning_enable(val: bool = True) -> None:

    

    torch._C._cuda_tunableop_tuning_enable(val)                              





def tuning_is_enabled() -> bool:

    

    return torch._C._cuda_tunableop_tuning_is_enabled()                              





def record_untuned_enable(val: bool = True) -> None:

    

    torch._C._cuda_record_untuned_enable(val)                              





def record_untuned_is_enabled() -> bool:

    

    return torch._C._cuda_record_untuned_is_enabled()                              





def set_max_tuning_duration(duration: int) -> None:

    

    torch._C._cuda_tunableop_set_max_tuning_duration(duration)                              





def get_max_tuning_duration() -> int:

    

    return torch._C._cuda_tunableop_get_max_tuning_duration()                              





def set_max_tuning_iterations(iterations: int) -> None:

    

    torch._C._cuda_tunableop_set_max_tuning_iterations(iterations)                              





def get_max_tuning_iterations() -> int:

    

    return torch._C._cuda_tunableop_get_max_tuning_iterations()                              





def set_filename(filename: str, insert_device_ordinal: bool = False) -> None:

    

    torch._C._cuda_tunableop_set_filename(filename, insert_device_ordinal)                              





def get_filename() -> str:

    

    return torch._C._cuda_tunableop_get_filename()                              





def get_results() -> tuple[str, str, str, float]:

    

    return torch._C._cuda_tunableop_get_results()                              





def get_validators() -> tuple[str, str]:

    

    return torch._C._cuda_tunableop_get_validators()                              





def write_file_on_exit(val: bool) -> None:

    

    torch._C._cuda_tunableop_write_file_on_exit(val)                              





def write_file(filename: Optional[str] = None) -> bool:

    

    if filename is None:

        filename = get_filename()

    return torch._C._cuda_tunableop_write_file(filename)                              





def read_file(filename: Optional[str] = None) -> bool:

    

    if filename is None:

        filename = get_filename()

    return torch._C._cuda_tunableop_read_file(filename)                              





def set_rotating_buffer_size(buffer_size: int) -> None:

    

    return torch._C._cuda_tunableop_set_rotating_buffer_size(buffer_size)                              





def get_rotating_buffer_size() -> int:

    

    return torch._C._cuda_tunableop_get_rotating_buffer_size()                              





def tune_gemm_in_file(filename: str) -> None:

    



    assert is_enabled()

    assert tuning_is_enabled()



    deviceid = torch.cuda.current_device()



    with open(filename) as file:

        for line in file:

            if line.startswith(("Gemm", "ScaledGemm")):

                _process_single_offline_gemm(line, deviceid)





def _gather_unique_untuned_gemm_from_files(filename_pattern: str) -> set[str]:

    

    unique_gemm_entries = set()                             



    for file_path in glob.glob(filename_pattern):

        with open(file_path) as file:

            for line in file:

                if line.startswith(("Gemm", "ScaledGemm")):

                    unique_gemm_entries.add(line)



    return unique_gemm_entries





def _gather_tunableop_results() -> None:

    

    gemm_lines = set()

    validator_lines = []



                                                                 

                                                                   

                                                             

                                                              

                                 

    results_filename = get_filename()                                            



    if (

        results_filename is not None and results_filename != ""

    ):                                                         

        dot_pos = results_filename.find(".")

        if dot_pos != -1 and dot_pos > 0:

                                                               

            filename_pattern = (

                results_filename[: dot_pos - 1] + "?" + results_filename[dot_pos:]

            )

        else:

            filename_pattern = ""                               

    else:                                                                     

        results_filename_env = os.getenv("PYTORCH_TUNABLEOP_FILENAME")

        if results_filename_env is None or results_filename_env == "":

            filename_pattern = "tunableop_results?.csv"

        elif "%d" in results_filename_env:

            filename_pattern = results_filename_env.replace("%d", "?")

        else:

            filename_pattern = results_filename_env.replace(".", "?.")



    assert "?" in filename_pattern



    FirstFile = False

    matching_files = glob.glob(filename_pattern)

    num_matching_files = len(matching_files)

    for file_path in matching_files:

        with open(file_path) as file:

            for line in file:

                if line.startswith("Validator"):

                    if not (FirstFile):

                                                             

                        validator_lines.append(line)

                else:

                    gemm_lines.add(line)



        FirstFile = True



    output_file = filename_pattern.replace("?", "_full0")



    with open(output_file, "w") as out_file:

        for line in validator_lines:

            out_file.write(line)

        for line in gemm_lines:

            out_file.write(line)



                                                    

    for i in range(1, num_matching_files):

        duplicate_file = output_file.replace("0", str(i))

        shutil.copy(output_file, duplicate_file)





def _create_matrices(

    m: int,

    n: int,

    k: int,

    lda: int,

    ldb: int,

    ldc: int,

    transA: bool,

    transB: bool,

    dtypeA: torch.dtype,

    deviceid: str,

    dtypeB: Optional[torch.dtype] = None,

    randn: bool = True,

    subMatrix: bool = False,

) -> tuple[torch.Tensor, torch.Tensor]:

    

                                                 

    fillA = 0.25

    fillB = 0.75



    if dtypeB is None:

        dtypeB = dtypeA



    if subMatrix:

                                                             

                                                                                 

                                                                                

                                                                               

                                    

        rowsA = rowsB = max(ldc, k)



        if randn:

            matA = torch.randn(rowsA, lda, dtype=dtypeA, device=deviceid)

            matB = torch.randn(rowsB, ldb, dtype=dtypeA, device=deviceid)

        else:

            matA = torch.full((rowsA, lda), fillA, dtype=dtypeB, device=deviceid)

            matB = torch.full((rowsB, ldb), fillB, dtype=dtypeB, device=deviceid)



        subA = matA[:k, :m].t() if transA else matA[:m, :k]

        subB = matB[:n, :k].t() if transB else matB[:k, :n]

        return subA, subB

    else:

        if randn:

            matA = (

                torch.rand(k, m, dtype=dtypeA, device=deviceid).t()

                if transA

                else torch.rand(m, k, dtype=dtypeA, device=deviceid)

            )

            matB = (

                torch.rand(n, k, dtype=dtypeB, device=deviceid).t()

                if transB

                else torch.rand(k, n, dtype=dtypeB, device=deviceid)

            )

        else:

            matA = (

                torch.full((k, m), fillA, dtype=dtypeA, device=deviceid).t()

                if transA

                else torch.full((m, k), fillA, dtype=dtypeA, device=deviceid)

            )

            matB = (

                torch.full((n, k), fillB, dtype=dtypeB, device=deviceid).t()

                if transB

                else torch.full((k, n), fillB, dtype=dtypeB, device=deviceid)

            )

        return matA, matB





def _create_batch_matrices(

    m: int,

    n: int,

    k: int,

    b: int,

    lda: int,

    ldb: int,

    ldc: int,

    transA: bool,

    transB: bool,

    dtype: torch.dtype,

    deviceid: str,

    subMatrix: bool = False,

) -> tuple[torch.Tensor, torch.Tensor]:

    

    if subMatrix:

                                                             

                                                                                 

                                                                                

                                                                               

                                    

        rowsA = rowsB = max(ldc, k)



        matA = torch.randn(b, rowsA, lda, dtype=dtype, device=deviceid)

        matB = torch.randn(b, rowsB, ldb, dtype=dtype, device=deviceid)



        subA = matA[:b, :k, :m].transpose(1, 2) if transA else matA[:b, :m, :k]

        subB = matB[:b, :n, :k].transpose(1, 2) if transB else matB[:b, :k, :n]

        return subA, subB

    else:

        matA = (

            torch.rand(b, k, m, dtype=dtype, device=deviceid)

            if transA

            else torch.rand(b, m, k, dtype=dtype, device=deviceid)

        )

        matB = (

            torch.rand(b, n, k, dtype=dtype, device=deviceid)

            if transB

            else torch.rand(b, k, n, dtype=dtype, device=deviceid)

        )

        matA = matA.transpose(1, 2) if transA else matA

        matB = matB.transpose(1, 2) if transB else matB

        return matA, matB





def _process_single_offline_gemm(untuned_gemm_line: str, gpu_id: int) -> None:

    



    deviceid = "cuda:" + str(gpu_id)



    dtype_dict = {

        "float": torch.float32,

        "tf32": torch.float32,

        "double": torch.float64,

        "BFloat16": torch.bfloat16,

        "Half": torch.half,

        "c10::complex<double>": torch.complex128,

        "c10::complex<float>": torch.complex64,

        "Float8_e4m3fn": torch.float8_e4m3fn,

        "Float8_e5m2": torch.float8_e5m2,

        "Float8_e4m3fnuz": torch.float8_e4m3fnuz,

        "Float8_e5m2fnuz": torch.float8_e5m2fnuz,

    }



    untuned_gemm = untuned_gemm_line.strip().split(",")[:]



    underscore_count = untuned_gemm[0].count("_")



                                           

    dtype = None

    dtypeA = None

    dtypeB = None

    dtypeC = None



                             

    if underscore_count == 2:

        [op_sig, data_type, layout] = untuned_gemm[0].split("_")

        transB = layout[0] == "T"

        transA = layout[1] == "T"

        dtype = dtype_dict.get(data_type)

        if data_type == "tf32":

                                                        

            torch.backends.cuda.matmul.allow_tf32 = True

        else:

            torch.backends.cuda.matmul.allow_tf32 = False



    else:              

        count = untuned_gemm[0].count("_")

        assert count in [6, 7]

        untuned_gemm_temp = untuned_gemm[0].split("_")

                                                    

                                          

        op_sig = untuned_gemm_temp[0]

        data_typeA = untuned_gemm_temp[1] + "_" + untuned_gemm_temp[2]

        data_typeB = untuned_gemm_temp[3] + "_" + untuned_gemm_temp[4]

        if count == 7:

            data_typeC = untuned_gemm_temp[5] + "_" + untuned_gemm_temp[6]

        else:

            data_typeC = untuned_gemm_temp[5]

        transB = untuned_gemm_temp[count][0] == "T"

        transA = untuned_gemm_temp[count][1] == "T"

        dtypeA = dtype_dict.get(data_typeA)

        dtypeB = dtype_dict.get(data_typeB)

        dtypeC = dtype_dict.get(data_typeC)



    untuned_gemm_temp = untuned_gemm[1].split("_")

    [n, m, k] = [int(g) for g in untuned_gemm_temp[1:4]]

    if op_sig == "GemmStridedBatchedTunableOp":

        assert untuned_gemm_temp[6] == "ld"

        [ldb, lda, ldc] = [int(g) for g in untuned_gemm_temp[7:10]]

    else:

        assert untuned_gemm_temp[4] == "ld"

        [ldb, lda, ldc] = [int(g) for g in untuned_gemm_temp[5:8]]



                           

    if all(item in [n, m, k] for item in [lda, ldb, ldc]):

        subMatrix = False

    else:

        subMatrix = True



    if op_sig == "GemmTunableOp":

                                         

        if m == 1 or n == 1 or k == 1:

            if (not transA) and (not transB):

                pass                     

            elif transA and n == 1:

                pass                     

            else:

                warnings.warn(

                    "Offline tuning is not supported for this GEMM. Use online tuning instead. "

                    + f"Skipped tuning for: {untuned_gemm[1]}"

                )

                return



                              

        if dtype is None or not isinstance(dtype, torch.dtype):

            raise TypeError(f"dtype must be a torch.dtype, but got {dtype}")



        matA, matB = _create_matrices(

            m, n, k, lda, ldb, ldc, transA, transB, dtype, deviceid, subMatrix=subMatrix

        )

        torch.mm(matA, matB)



    elif op_sig == "GemmStridedBatchedTunableOp":

                                         

        if m == 1 or n == 1 or k == 1:

            warnings.warn(

                "Offline tuning is not support for this GEMM. Use online tuning instead. "

                + f"Skipped tuning for: {untuned_gemm[1]}"

            )

            return



        [b] = [int(g) for g in untuned_gemm_temp[5:6]]



                              

        if dtype is None or not isinstance(dtype, torch.dtype):

            raise TypeError(f"dtype must be a torch.dtype, but got {dtype}")



        matA, matB = _create_batch_matrices(

            m,

            n,

            k,

            b,

            lda,

            ldb,

            ldc,

            transA,

            transB,

            dtype,

            deviceid,

            subMatrix=subMatrix,

        )

        torch.bmm(matA, matB)

    elif op_sig == "ScaledGemmTunableOp":

                                               

        assert transB is True

        assert transA is False



                              

        if dtypeA is None or not isinstance(dtypeA, torch.dtype):

            raise TypeError(f"dtype must be a torch.dtype, but got {dtypeA}")



        matA, matB = _create_matrices(

            m,

            n,

            k,

            lda,

            ldb,

            ldc,

            transA,

            transB,

            dtypeA,

            deviceid,

            dtypeB=dtypeB,

            randn=False,

            subMatrix=subMatrix,

        )



        assert untuned_gemm_temp[8] == "rw"

        if untuned_gemm_temp[9] == "1":

            rowwise = True

        else:

            rowwise = False

        if rowwise:

            scaleA = (

                torch.ones((1, m), device=deviceid)

                if transA

                else torch.ones((m, 1), device=deviceid)

            )

            scaleB = (

                torch.ones((1, n), device=deviceid)

                if transB

                else torch.ones((n, 1), device=deviceid)

            )

        else:

            scaleA = torch.tensor(0.8, device=deviceid)

            scaleB = torch.tensor(0.9, device=deviceid)



        assert untuned_gemm_temp[10] == "bias"

        if untuned_gemm_temp[11] == "None":                  

            torch._scaled_mm(

                matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=dtypeC

            )

        else:                       

            fillbias = 0.10

            bias_dtype = dtype_dict.get(untuned_gemm_temp[11])

            bias = (

                torch.full((n,), fillbias, dtype=bias_dtype, device=deviceid)

                if transB

                else torch.full((m,), fillbias, dtype=bias_dtype, device=deviceid)

            )

            torch._scaled_mm(

                matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=dtypeC, bias=bias

            )



    elif op_sig == "GemmAndBiasTunableOp":

                       

        assert transA != transB



                              

        if dtype is None or not isinstance(dtype, torch.dtype):

            raise TypeError(f"dtype must be a torch.dtype, but got {dtype}")



        bias = torch.rand(n, dtype=dtype, device=deviceid)



        X, matA = _create_matrices(

            m, n, k, lda, ldb, ldc, transA, transB, dtype, deviceid, subMatrix=subMatrix

        )

        matA = matA.t()

        torch.nn.functional.linear(X, matA, bias)

    else:

        warnings.warn(f"error: unknown op {op_sig}")





def _check_tuning_assertions() -> None:

    



    if is_enabled() is False:

        warnings.warn("TunableOp was disabled. Trying to enable now.")

        enable(True)

    assert is_enabled() is True

    assert tuning_is_enabled() is True

    assert record_untuned_is_enabled() is False





def mgpu_tune_gemm_in_file(filename_pattern: str, num_gpus: int) -> None:

    

    unique_gemm_entries = _gather_unique_untuned_gemm_from_files(filename_pattern)



    total_gpus = torch.cuda.device_count()



    assert 1 <= num_gpus <= total_gpus



    mp_context = mp.get_context("spawn")



    futures = []                              

    flush_results = []                              



                                                       

    h = 0

    with concurrent.futures.ProcessPoolExecutor(

        max_workers=num_gpus,

        mp_context=mp_context,

        initializer=_check_tuning_assertions,

    ) as executor:

                                                               

                                                                       

                                                                   

                                           



        for line in unique_gemm_entries:

            future = executor.submit(_process_single_offline_gemm, line, h)

            futures.append(future)

            h = (h + 1) % num_gpus



        for future in concurrent.futures.as_completed(futures):

            future.result()



        for g in range(num_gpus):

            flush_result = executor.submit(write_file)

            flush_results.append(flush_result)



        for flush_result in concurrent.futures.as_completed(flush_results):

            flush_result.result()



    torch.cuda.synchronize()



    _gather_tunableop_results()

