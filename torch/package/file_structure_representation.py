                          



from .glob_group import GlobGroup, GlobPattern





__all__ = ["Directory"]





class Directory:

    



    def __init__(self, name: str, is_dir: bool):

        self.name = name

        self.is_dir = is_dir

        self.children: dict[str, Directory] = {}



    def _get_dir(self, dirs: list[str]) -> "Directory":

        

        if len(dirs) == 0:

            return self

        dir_name = dirs[0]

        if dir_name not in self.children:

            self.children[dir_name] = Directory(dir_name, True)

        return self.children[dir_name]._get_dir(dirs[1:])



    def _add_file(self, file_path: str):

        

        *dirs, file = file_path.split("/")

        dir = self._get_dir(dirs)

        dir.children[file] = Directory(file, False)



    def has_file(self, filename: str) -> bool:

        

        lineage = filename.split("/", maxsplit=1)

        child = lineage[0]

        grandchildren = lineage[1] if len(lineage) > 1 else None

        if child in self.children.keys():

            if grandchildren is None:

                return True

            else:

                return self.children[child].has_file(grandchildren)

        return False



    def __str__(self):

        str_list: list[str] = []

        self._stringify_tree(str_list)

        return "".join(str_list)



    def _stringify_tree(

        self,

        str_list: list[str],

        preamble: str = "",

        dir_ptr: str = "\u2500\u2500\u2500 ",

    ):

        

        space = "    "

        branch = "\u2502   "

        tee = "\u251c\u2500\u2500 "

        last = "\u2514\u2500\u2500 "



                                             

        str_list.append(f"{preamble}{dir_ptr}{self.name}\n")



                                                  

        if dir_ptr == tee:

            preamble = preamble + branch

        else:

            preamble = preamble + space



        file_keys: list[str] = []

        dir_keys: list[str] = []

        for key, val in self.children.items():

            if val.is_dir:

                dir_keys.append(key)

            else:

                file_keys.append(key)



        for index, key in enumerate(sorted(dir_keys)):

            if (index == len(dir_keys) - 1) and len(file_keys) == 0:

                self.children[key]._stringify_tree(str_list, preamble, last)

            else:

                self.children[key]._stringify_tree(str_list, preamble, tee)

        for index, file in enumerate(sorted(file_keys)):

            pointer = last if (index == len(file_keys) - 1) else tee

            str_list.append(f"{preamble}{pointer}{file}\n")





def _create_directory_from_file_list(

    filename: str,

    file_list: list[str],

    include: "GlobPattern" = "**",

    exclude: "GlobPattern" = (),

) -> Directory:

    

    glob_pattern = GlobGroup(include, exclude=exclude, separator="/")



    top_dir = Directory(filename, True)

    for file in file_list:

        if glob_pattern.matches(file):

            top_dir._add_file(file)

    return top_dir

