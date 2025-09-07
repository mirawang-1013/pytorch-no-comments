                      



import re





                                             

with open(".github/scripts/runner_determinator.py") as script_file:

    script_content = script_file.read()



                                                                         

indented_script_content = "\n".join(

    [" " * 10 + line if line else line for line in script_content.splitlines()]

)



                                               

with open(".github/workflows/_runner-determinator.yml") as yml_file:

    yml_content = yml_file.read()



                                         

new_yml_content = re.sub(

    r"(cat <<EOF > runner_determinator.py\n)(.*?)(\n\s+EOF)",

    lambda match: match.group(1) + indented_script_content + match.group(3),

    yml_content,

    flags=re.DOTALL,

)



                                                            

with open(".github/workflows/_runner-determinator.yml", "w") as yml_file:

    yml_file.write(new_yml_content)



print("Updated _runner-determinator.yml with the contents of runner_determinator.py")

