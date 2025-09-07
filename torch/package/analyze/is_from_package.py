from types import ModuleType

from typing import Any



from .._mangling import is_mangled





def is_from_package(obj: Any) -> bool:

    

    if type(obj) == ModuleType:

        return is_mangled(obj.__name__)

    else:

        return is_mangled(type(obj).__module__)

