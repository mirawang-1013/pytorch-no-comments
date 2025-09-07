



import sys



import yaml





root_operators = {}

traced_operators = {}

kernel_metadata = {}



with open(sys.argv[1]) as input_yaml_file:

    model_infos = yaml.safe_load(input_yaml_file)

    for info in model_infos:

        for op in info["root_operators"]:

                                        

            root_operators[op] = 1 + (root_operators[op] if op in root_operators else 0)

        for op in info["traced_operators"]:

                                        

            traced_operators[op] = 1 + (

                traced_operators[op] if op in traced_operators else 0

            )

                                      

        for kernal, dtypes in info["kernel_metadata"].items():

            new_dtypes = dtypes + (

                kernel_metadata[kernal] if kernal in kernel_metadata else []

            )

            kernel_metadata[kernal] = list(set(new_dtypes))





                                                             

namespaces = ["aten", "prepacked", "prim", "quantized"]

root_operators = {

    x: root_operators[x] for x in root_operators if x.split("::")[0] in namespaces

}

traced_operators = {

    x: traced_operators[x] for x in traced_operators if x.split("::")[0] in namespaces

}



out_path = "test/mobile/model_test/model_ops.yaml"

with open(out_path, "w") as f:

    yaml.safe_dump({"root_operators": root_operators}, f)

