                          

"""Import mangling.
See mangling.md for details.
"""



import re





_mangle_index = 0





class PackageMangler:

    



    def __init__(self) -> None:

        global _mangle_index

        self._mangle_index = _mangle_index

                                    

        _mangle_index += 1

                                                                      

                                                                       

                                                    

        self._mangle_parent = f"<torch_package_{self._mangle_index}>"



    def mangle(self, name) -> str:

        assert len(name) != 0

        return self._mangle_parent + "." + name



    def demangle(self, mangled: str) -> str:

        

        if mangled.startswith(self._mangle_parent + "."):

            return mangled.partition(".")[2]



                               

        return mangled



    def parent_name(self):

        return self._mangle_parent





def is_mangled(name: str) -> bool:

    return bool(re.match(r"<torch_package_\d+>", name))





def demangle(name: str) -> str:

    

    if is_mangled(name):

        _first, sep, last = name.partition(".")

                                                                          

                                      

        return last if len(sep) != 0 else ""

    return name





def get_mangle_prefix(name: str) -> str:

    return name.partition(".")[0] if is_mangled(name) else name

