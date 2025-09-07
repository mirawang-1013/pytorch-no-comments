



import json



import click

import pulp





def parse_log_file(file_path):

    with open(file_path) as f:

        logs = json.load(f)



    occurrence_count = {}

    benchmark_logs = {}



                    

    for entry in logs:

        if "invoke" in entry:

            shape = entry["invoke"]

            if shape not in occurrence_count:

                occurrence_count[shape] = 0

            occurrence_count[shape] += 1

        else:

            for shape, timings in entry.items():

                if shape not in benchmark_logs:

                    benchmark_logs[shape] = []

                benchmark_logs[shape].extend(timings)



    return occurrence_count, benchmark_logs





def optimize_templates(N, occurrence_count, benchmark_logs, verbose=False):

                                                                    

    triton_templates = set()

    for timings in benchmark_logs.values():

        for timing in timings:

            if timing["type"] == "triton":

                triton_templates.add(

                    (

                        timing["BLOCK_M"],

                        timing["BLOCK_N"],

                        timing["BLOCK_K"],

                        timing["num_stages"],

                        timing["num_warps"],

                    )

                )



                            

    if verbose:

        print("Occurrence Count:", occurrence_count)

        print("Triton Templates:", triton_templates)



                                                               

    template_vars = {

        template: pulp.LpVariable(f"Template_{template}", 0, 1, pulp.LpBinary)

        for template in triton_templates

    }



                                                               

    selection_vars = {

        (shape, "cublas"): pulp.LpVariable(

            f"Select_{shape}_cublas", 0, 1, pulp.LpBinary

        )

        for shape in occurrence_count

    }

    for shape in occurrence_count:

        for template in triton_templates:

            selection_vars[(shape, template)] = pulp.LpVariable(

                f"Select_{shape}_{template}", 0, 1, pulp.LpBinary

            )



                                                 

    min_time_vars = pulp.LpVariable.dicts(

        "MinTime", occurrence_count.keys(), 0, None, pulp.LpContinuous

    )



                        

    prob = pulp.LpProblem("MatrixMultiplicationOptimization", pulp.LpMinimize)



                                                 

    prob += pulp.lpSum(

        [occurrence_count[shape] * min_time_vars[shape] for shape in occurrence_count]

    )



                                               

    prob += pulp.lpSum([template_vars[template] for template in triton_templates]) == N



                                                  

    triton_options_per_shape = {}



                                                   

    for shape in occurrence_count:

                         

        cublas_times = [

            timing["time"]

            for timing in benchmark_logs[shape]

            if timing["type"] == "cublas"

        ]

        min_cublas_time = min(cublas_times)



                                

        triton_options = []

        for template in triton_templates:

            triton_times = [

                timing["time"]

                for timing in benchmark_logs[shape]

                if timing["type"] == "triton"

                and (

                    timing["BLOCK_M"],

                    timing["BLOCK_N"],

                    timing["BLOCK_K"],

                    timing["num_stages"],

                    timing["num_warps"],

                )

                == template

            ]

            if triton_times:

                min_triton_time = min(triton_times)

                triton_options.append((min_triton_time, template))



                                           

        triton_options_per_shape[shape] = triton_options



                                                                     

        prob += (

            pulp.lpSum(

                [selection_vars[(shape, "cublas")]]

                + [

                    selection_vars[(shape, template)]

                    for triton_time, template in triton_options

                ]

            )

            == 1

        )



                                                                        

        prob += min_time_vars[shape] == (

            selection_vars[(shape, "cublas")] * min_cublas_time

            + pulp.lpSum(

                [

                    selection_vars[(shape, template)] * triton_time

                    for triton_time, template in triton_options

                ]

            )

        )



                                                                                                      

        for triton_time, template in triton_options:

            prob += selection_vars[(shape, template)] <= template_vars[template]



                           

    if verbose:

        print("Constraints:")

        for constraint in prob.constraints.values():

            print(constraint)



                                              

    prob.solve(pulp.PULP_CBC_CMD(msg=False))



                                                            

    selected_templates = [

        template

        for template in triton_templates

        if pulp.value(template_vars[template]) == 1

    ]

    total_time = sum(

        pulp.value(min_time_vars[shape]) * occurrence_count[shape]

        for shape in occurrence_count

    )



                                                              

    if verbose:

        print("Decision Variable Values:")

        for var in prob.variables():

            print(f"{var.name} = {var.varValue}")



                             

    if verbose:

        for shape in occurrence_count:

            print(f"Shape: {shape}")

            print(f"  Min Time: {pulp.value(min_time_vars[shape])}")

            print(f"  Occurrences: {occurrence_count[shape]}")

            print(

                f"  Min CuBLAS Time: {min_cublas_time} Selected: {pulp.value(selection_vars[(shape, 'cublas')])}"

            )

            for triton_time, template in triton_options_per_shape[shape]:

                print(

                    f"  Triton Template: {template} Time: {triton_time} Selected: {pulp.value(selection_vars[(shape, template)])}"

                )



    return selected_templates, total_time





                                                        

@click.command()

@click.argument("filename")

@click.option("--min-templates", default=0, help="Minimum number of templates.")

@click.option("--max-templates", default=10, help="Maximum number of templates.")

@click.option("--verbose", is_flag=True, help="Enable verbose output.")

def main(filename, min_templates, max_templates, verbose):

    occurrence_count, benchmark_logs = parse_log_file(filename)

    times = []

    for N in range(min_templates, max_templates + 1):

        selected_templates, total_time = optimize_templates(

            N, occurrence_count, benchmark_logs, verbose

        )

        print(f"N = {N}")

        print(f"Selected Templates: {selected_templates}")

        print(f"Total Weighted Time: {total_time}")

        times.append(total_time)

    print(times)





if __name__ == "__main__":

    main()

