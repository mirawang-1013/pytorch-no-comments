                          

import _compat_pickle

import pickle



from .importer import Importer





class PackageUnpickler(pickle._Unpickler):                              

    



    def __init__(self, importer: Importer, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self._importer = importer



    def find_class(self, module, name):

                                       

        if self.proto < 3 and self.fix_imports:                              

            if (module, name) in _compat_pickle.NAME_MAPPING:

                module, name = _compat_pickle.NAME_MAPPING[(module, name)]

            elif module in _compat_pickle.IMPORT_MAPPING:

                module = _compat_pickle.IMPORT_MAPPING[module]

        mod = self._importer.import_module(module)

        return getattr(mod, name)

