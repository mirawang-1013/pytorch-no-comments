from torch.package.package_exporter import PackagingError





__all__ = ["find_first_use_of_broken_modules"]





def find_first_use_of_broken_modules(exc: PackagingError) -> dict[str, list[str]]:

    



    assert isinstance(exc, PackagingError), "exception must be a PackagingError"

    uses = {}

    broken_module_names = [

        m for m, attr in exc.dependency_graph.nodes.items() if attr.get("error", False)

    ]

    for module_name in broken_module_names:

        path = exc.dependency_graph.first_path(module_name)

        uses[module_name] = path

    return uses

