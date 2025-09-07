import logging

import os

import textwrap

from dataclasses import dataclass

from pathlib import Path

from typing import Optional



from cli.lib.common.cli_helper import BaseRunner

from cli.lib.common.docker_helper import local_image_exists

from cli.lib.common.envs_helper import (

    env_bool_field,

    env_path_field,

    env_str_field,

    with_params_help,

)

from cli.lib.common.gh_summary import (

    gh_summary_path,

    summarize_content_from_file,

    summarize_wheels,

)

from cli.lib.common.path_helper import (

    copy,

    ensure_dir_exists,

    force_create_dir,

    get_path,

    is_path_exist,

)

from cli.lib.common.utils import run_command

from cli.lib.core.vllm.lib import clone_vllm, summarize_build_info





logger = logging.getLogger(__name__)





                                         

_DEFAULT_RESULT_PATH = "./shared"



                                                                                         

_VLLM_TEMP_FOLDER = "tmp"





@dataclass

class VllmBuildParameters:

    



                                                                                     

                                                            

                                                                                           

    use_torch_whl: bool = env_bool_field("USE_TORCH_WHEEL", True)

    torch_whls_path: Path = env_path_field("TORCH_WHEELS_PATH", "./dist")



                                                                                                   

                                                         

                                                                          

    use_local_base_image: bool = env_bool_field("USE_LOCAL_BASE_IMAGE", True)

    base_image: str = env_str_field("BASE_IMAGE")



                                                                                             

                                                                      

                                                                                 

    use_local_dockerfile: bool = env_bool_field("USE_LOCAL_DOCKERFILE", True)

    dockerfile_path: Path = env_path_field(

        "DOCKERFILE_PATH", ".github/ci_configs/vllm/Dockerfile.tmp_vllm"

    )



                                                                           

    output_dir: Path = env_path_field("OUTPUT_DIR", "external/vllm")



                                                                               

    target_stage: str = env_str_field("TARGET_STAGE", "export-wheels")



    tag_name: str = env_str_field("TAG", "vllm-wheels")



    cuda_version: str = env_str_field("CUDA_VERSION", "12.8.1")



    python_version: str = env_str_field("PYTHON_VERSION", "3.12")



    max_jobs: str = env_str_field("MAX_JOBS", "64")



    sccache_bucket: str = env_str_field("SCCACHE_BUCKET")



    sccache_region: str = env_str_field("SCCACHE_REGION")



    torch_cuda_arch_list: str = env_str_field("TORCH_CUDA_ARCH_LIST", "8.9")



    def __post_init__(self):

        checks = [

            (

                self.use_torch_whl,        

                True,                 

                "torch_whls_path",            

                is_path_exist,              

                "TORCH_WHEELS_PATH is not provided, but USE_TORCH_WHEEL is set to 1",

            ),

            (

                self.use_local_base_image,

                True,

                "base_image",

                local_image_exists,

                f"BASE_IMAGE {self.base_image} does not found, but USE_LOCAL_BASE_IMAGE is set to 1",

            ),

            (

                self.use_local_dockerfile,

                True,

                "dockerfile_path",

                is_path_exist,

                " DOCKERFILE_PATH path does not found, but USE_LOCAL_DOCKERFILE is set to 1",

            ),

        ]

        for flag, trigger_value, attr_name, check_func, error_msg in checks:

            value = getattr(self, attr_name)

            if flag == trigger_value:

                if not value or not check_func(value):

                    raise ValueError(error_msg)

            else:

                logger.info("flag  %s is not set", flag)

        if not self.output_dir:

            raise ValueError("missing required output_dir")





@with_params_help(VllmBuildParameters)

class VllmBuildRunner(BaseRunner):

    



    def __init__(self, args=None):

        self.work_directory = "vllm"



    def run(self):

        

        inputs = VllmBuildParameters()

        logger.info("Running vllm build with inputs: %s", inputs)

        vllm_commit = clone_vllm()



        self.cp_dockerfile_if_exist(inputs)

                                                                     

        self.cp_torch_whls_if_exist(inputs)



                                                                     

        ensure_dir_exists(Path(inputs.output_dir))



        cmd = self._generate_docker_build_cmd(inputs)

        logger.info("Running docker build: \n %s", cmd)



        try:

            run_command(cmd, cwd="vllm", env=os.environ.copy())

        finally:

            self.genearte_vllm_build_summary(vllm_commit, inputs)



    def genearte_vllm_build_summary(

        self, vllm_commit: str, inputs: VllmBuildParameters

    ):

        if not gh_summary_path():

            return logger.info("Skipping, not detect GH Summary env var....")

        logger.info("Generate GH Summary ...")

                                   

        summarize_build_info(vllm_commit)



                                        

        vllm_artifact_dir = inputs.output_dir / "wheels"

        summarize_content_from_file(

            vllm_artifact_dir,

            "build_summary.txt",

            title="Vllm build env pip package summary",

        )

        summarize_wheels(

            inputs.torch_whls_path, max_depth=3, title="Torch Wheels Artifacts"

        )

        summarize_wheels(vllm_artifact_dir, max_depth=3, title="Vllm Wheels Artifacts")



    def cp_torch_whls_if_exist(self, inputs: VllmBuildParameters) -> str:

        if not inputs.use_torch_whl:

            return ""

        tmp_dir = f"./{self.work_directory}/{_VLLM_TEMP_FOLDER}"

        tmp_path = Path(tmp_dir)

        force_create_dir(tmp_path)

        copy(inputs.torch_whls_path, tmp_dir)

        return tmp_dir



    def cp_dockerfile_if_exist(self, inputs: VllmBuildParameters):

        if not inputs.use_local_dockerfile:

            logger.info("using vllm default dockerfile.torch_nightly for build")

            return

        dockerfile_path = get_path(inputs.dockerfile_path, resolve=True)

        vllm_torch_dockerfile = Path(

            f"./{self.work_directory}/docker/Dockerfile.nightly_torch"

        )

        copy(dockerfile_path, vllm_torch_dockerfile)



    def get_result_path(self, path):

        

        if not path:

            path = _DEFAULT_RESULT_PATH

        abs_path = get_path(path, resolve=True)

        return abs_path



    def _get_torch_wheel_path_arg(self, torch_whl_dir: Optional[Path]) -> str:

        if not torch_whl_dir:

            return ""

        return f"--build-arg TORCH_WHEELS_PATH={_VLLM_TEMP_FOLDER}"



    def _get_base_image_args(self, inputs: VllmBuildParameters) -> tuple[str, str, str]:

        

        if not inputs.use_local_base_image:

            return "", "", ""



        base_image = inputs.base_image



                                                                          

        base_image_arg = f"--build-arg BUILD_BASE_IMAGE={base_image}"

        final_base_image_arg = f"--build-arg FINAL_BASE_IMAGE={base_image}"



        if local_image_exists(base_image):

            pull_flag = "--pull=false"

            return base_image_arg, final_base_image_arg, pull_flag

        logger.info(

            "[INFO] Local image not found:%s will try to pull from remote", {base_image}

        )

        return base_image_arg, final_base_image_arg, ""



    def _generate_docker_build_cmd(

        self,

        inputs: VllmBuildParameters,

    ) -> str:

        base_image_arg, final_base_image_arg, pull_flag = self._get_base_image_args(

            inputs

        )

        torch_arg = self._get_torch_wheel_path_arg(inputs.torch_whls_path)



        return textwrap.dedent(

            f"""
            docker buildx build \
                --output type=local,dest={inputs.output_dir} \
                -f docker/Dockerfile.nightly_torch \
                {pull_flag} \
                {torch_arg} \
                {base_image_arg} \
                {final_base_image_arg} \
                --build-arg max_jobs={inputs.max_jobs} \
                --build-arg CUDA_VERSION={inputs.cuda_version} \
                --build-arg PYTHON_VERSION={inputs.python_version} \
                --build-arg USE_SCCACHE={int(bool(inputs.sccache_bucket and inputs.sccache_region))} \
                --build-arg SCCACHE_BUCKET_NAME={inputs.sccache_bucket} \
                --build-arg SCCACHE_REGION_NAME={inputs.sccache_region} \
                --build-arg torch_cuda_arch_list='{inputs.torch_cuda_arch_list}' \
                --target {inputs.target_stage} \
                -t {inputs.tag_name} \
                --progress=plain .
        """

        ).strip()

