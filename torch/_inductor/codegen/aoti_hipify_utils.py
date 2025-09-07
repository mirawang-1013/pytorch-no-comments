import re



import torch

from torch.utils.hipify.hipify_python import PYTORCH_MAP, PYTORCH_TRIE





                                                                                                          

        

                                                 

        

                                                                                                 





def maybe_hipify_code_wrapper(source_codes: str, force_hipify: bool = False) -> str:

    if torch.version.hip is None and not force_hipify:

        return source_codes



    def c2_repl(m: re.Match[str]) -> object:

        return PYTORCH_MAP[m.group(0)]



                                                                             

                                                                                

                                                                                 

                                                



                                                                                             

                                                                                                    

    RE_PYTORCH_PREPROCESSOR = re.compile(rf"({PYTORCH_TRIE.export_to_regex()})(?=\W)")



    source_codes = RE_PYTORCH_PREPROCESSOR.sub(c2_repl, source_codes)                          

    return source_codes

