from __future__ import annotations



from typing import Any, TYPE_CHECKING





if TYPE_CHECKING:

    from collections.abc import Generator



    from ..ir import Layout

    from ..kernel_inputs import KernelInputs





class TemplateConfigHeuristics:

    def get_template_configs(

        self,

        kernel_inputs: KernelInputs,

        layout: Layout,

        op_name: str,

    ) -> Generator[dict[str, Any], None, None]:

        

                                                                               

                                                                 

        yield from []

