import argparse

import bisect

import itertools

import os

import random



import numpy as np





"""Performance microbenchmarks's utils.

This module contains utilities for writing microbenchmark tests.
"""



                                                       

_reserved_keywords = {"probs", "total_samples", "tags"}

_supported_devices = {"cpu", "cuda"}





def shape_to_string(shape):

    return ", ".join([str(x) for x in shape])





def str2bool(v):

    if isinstance(v, bool):

        return v

    if v.lower() in ("yes", "true", "t", "y", "1"):

        return True

    elif v.lower() in ("no", "false", "f", "n", "0"):

        return False

    else:

        raise argparse.ArgumentTypeError("Boolean value expected.")





def numpy_random(dtype, *shapes):

    

                                                           

                                  

    return np.random.rand(*shapes).astype(dtype)





def set_omp_threads(num_threads):

    existing_value = os.environ.get("OMP_NUM_THREADS", "")

    if existing_value != "":

        print(

            f"Overwriting existing OMP_NUM_THREADS value: {existing_value}; Setting it to {num_threads}."

        )

    os.environ["OMP_NUM_THREADS"] = str(num_threads)





def set_mkl_threads(num_threads):

    existing_value = os.environ.get("MKL_NUM_THREADS", "")

    if existing_value != "":

        print(

            f"Overwriting existing MKL_NUM_THREADS value: {existing_value}; Setting it to {num_threads}."

        )

    os.environ["MKL_NUM_THREADS"] = str(num_threads)





def cross_product(*inputs):

    

    return list(itertools.product(*inputs))





def get_n_rand_nums(min_val, max_val, n):

    random.seed((1 << 32) - 1)

    return random.sample(range(min_val, max_val), n)





def generate_configs(**configs):

    

    assert "sample_func" in configs, "Missing sample_func to generate configs"

    result = []

    for key, values in configs.items():

        if key == "sample_func":

            continue

        tmp_result = []

        for value in values:

            tmp_result.append({key: value})

        result.append(tmp_result)



    results = configs["sample_func"](*result)

    return results





def cross_product_configs(**configs):

    

    _validate(configs)

    configs_attrs_list = []

    for key, values in configs.items():

        tmp_results = [{key: value} for value in values]

        configs_attrs_list.append(tmp_results)



                                                      

                                                                             

                                                                      

    generated_configs = list(itertools.product(*configs_attrs_list))

    return generated_configs





def _validate(configs):

    

    if "device" in configs:

        for v in configs["device"]:

            assert v in _supported_devices, "Device needs to be a string."





def config_list(**configs):

    

    generated_configs = []

    reserved_names = ["attrs", "attr_names", "tags"]

    if any(attr not in configs for attr in reserved_names):

        raise ValueError("Missing attrs in configs")



    _validate(configs)



    cross_configs = None

    if "cross_product_configs" in configs:

        cross_configs = cross_product_configs(**configs["cross_product_configs"])



    for inputs in configs["attrs"]:

        tmp_result = [

            {configs["attr_names"][i]: input_value}

            for i, input_value in enumerate(inputs)

        ]

                            

                                                               

                                                                   

                                               

        tmp_result.append({"tags": "_".join(configs["tags"])})

        if cross_configs:

            generated_configs += [tmp_result + list(config) for config in cross_configs]

        else:

            generated_configs.append(tmp_result)



    return generated_configs





def attr_probs(**probs):

    

    return probs





class RandomSample:

    def __init__(self, configs):

        self.saved_cum_distribution = {}

        self.configs = configs



    def _distribution_func(self, key, weights):

        

        if key in self.saved_cum_distribution:

            return self.saved_cum_distribution[key]



        total = sum(weights)

        result = []

        cumsum = 0

        for w in weights:

            cumsum += w

            result.append(cumsum / total)

        self.saved_cum_distribution[key] = result

        return result



    def _random_sample(self, key, values, weights):

        

                                                                               

        assert len(values) == len(weights)

        _distribution_func_vals = self._distribution_func(key, weights)

        x = random.random()

        idx = bisect.bisect(_distribution_func_vals, x)



        assert idx <= len(values), "Wrong index value is returned"

                                                                               

                                                                 

        if idx == len(values):

            idx -= 1

        return values[idx]



    def get_one_set_of_inputs(self):

        tmp_attr_list = []

        for key, values in self.configs.items():

            if key in _reserved_keywords:

                continue

            value = self._random_sample(key, values, self.configs["probs"][str(key)])

            tmp_results = {key: value}

            tmp_attr_list.append(tmp_results)

        return tmp_attr_list





def random_sample_configs(**configs):

    

    if "probs" not in configs:

        raise ValueError(

            "probs is missing. Consider adding probs or using other config functions"

        )



    configs_attrs_list = []

    randomsample = RandomSample(configs)

    for i in range(configs["total_samples"]):

        tmp_attr_list = randomsample.get_one_set_of_inputs()

        tmp_attr_list.append({"tags": "_".join(configs["tags"])})

        configs_attrs_list.append(tmp_attr_list)

    return configs_attrs_list





def op_list(**configs):

    

    generated_configs = []

    if "attrs" not in configs:

        raise ValueError("Missing attrs in configs")

    for inputs in configs["attrs"]:

        tmp_result = {

            configs["attr_names"][i]: input_value

            for i, input_value in enumerate(inputs)

        }

        generated_configs.append(tmp_result)

    return generated_configs





def get_operator_range(chars_range):

    

    if chars_range == "None" or chars_range is None:

        return None



    if all(item not in chars_range for item in [",", "-"]):

        raise ValueError(

            "The correct format for operator_range is "

            "<start>-<end>, or <point>, <start>-<end>"

        )



    ops_start_chars_set = set()

    ranges = chars_range.split(",")

    for item in ranges:

        if len(item) == 1:

            ops_start_chars_set.add(item.lower())

            continue

        start, end = item.split("-")

        ops_start_chars_set.update(

            chr(c).lower() for c in range(ord(start), ord(end) + 1)

        )

    return ops_start_chars_set





def process_arg_list(arg_list):

    if arg_list == "None":

        return None



    return [fr.strip() for fr in arg_list.split(",") if len(fr.strip()) > 0]

