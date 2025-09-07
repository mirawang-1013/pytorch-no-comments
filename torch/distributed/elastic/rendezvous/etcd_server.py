                      

                          



                                                  

                      

 

                                                                       

                                                         

import atexit

import logging

import os

import shlex

import shutil

import socket

import subprocess

import tempfile

import time

from typing import Optional, TextIO, Union





try:

    import etcd                        

except ModuleNotFoundError:

    pass





logger = logging.getLogger(__name__)





def find_free_port():

    

    addrs = socket.getaddrinfo(

        host="localhost", port=None, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM

    )



    for addr in addrs:

        family, type, proto, _, _ = addr

        try:

            s = socket.socket(family, type, proto)

            s.bind(("localhost", 0))

            s.listen(0)

            return s

        except OSError as e:

            s.close()                                    

            print(f"Socket creation attempt failed: {e}")

    raise RuntimeError("Failed to create a socket")





def stop_etcd(subprocess, data_dir: Optional[str] = None):

    if subprocess and subprocess.poll() is None:

        logger.info("stopping etcd server")

        subprocess.terminate()

        subprocess.wait()



    if data_dir:

        logger.info("deleting etcd data dir: %s", data_dir)

        shutil.rmtree(data_dir, ignore_errors=True)





class EtcdServer:

    



    def __init__(self, data_dir: Optional[str] = None):

        self._port = -1

        self._host = "localhost"



        root = os.path.dirname(__file__)

        default_etcd_bin = os.path.join(root, "bin/etcd")

        self._etcd_binary_path = os.environ.get(

            "TORCHELASTIC_ETCD_BINARY_PATH", default_etcd_bin

        )

        if not os.path.isfile(self._etcd_binary_path):

            self._etcd_binary_path = "etcd"



        self._base_data_dir = (

            data_dir if data_dir else tempfile.mkdtemp(prefix="torchelastic_etcd_data")

        )

        self._etcd_cmd = None

        self._etcd_proc: Optional[subprocess.Popen] = None



    def _get_etcd_server_process(self) -> subprocess.Popen:

        if not self._etcd_proc:

            raise RuntimeError(

                "No etcd server process started. Call etcd_server.start() first"

            )

        else:

            return self._etcd_proc



    def get_port(self) -> int:

        

        return self._port



    def get_host(self) -> str:

        

        return self._host



    def get_endpoint(self) -> str:

        

        return f"{self._host}:{self._port}"



    def start(

        self,

        timeout: int = 60,

        num_retries: int = 3,

        stderr: Union[int, TextIO, None] = None,

    ) -> None:

        

        curr_retries = 0

        while True:

            try:

                data_dir = os.path.join(self._base_data_dir, str(curr_retries))

                os.makedirs(data_dir, exist_ok=True)

                return self._start(data_dir, timeout, stderr)

            except Exception as e:

                curr_retries += 1

                stop_etcd(self._etcd_proc)

                logger.warning(

                    "Failed to start etcd server, got error: %s, retrying", str(e)

                )

                if curr_retries >= num_retries:

                    shutil.rmtree(self._base_data_dir, ignore_errors=True)

                    raise

        atexit.register(stop_etcd, self._etcd_proc, self._base_data_dir)



    def _start(

        self, data_dir: str, timeout: int = 60, stderr: Union[int, TextIO, None] = None

    ) -> None:

        sock = find_free_port()

        sock_peer = find_free_port()

        self._port = sock.getsockname()[1]

        peer_port = sock_peer.getsockname()[1]



        etcd_cmd = shlex.split(

            " ".join(

                [

                    self._etcd_binary_path,

                    "--enable-v2",

                    "--data-dir",

                    data_dir,

                    "--listen-client-urls",

                    f"http://{self._host}:{self._port}",

                    "--advertise-client-urls",

                    f"http://{self._host}:{self._port}",

                    "--listen-peer-urls",

                    f"http://{self._host}:{peer_port}",

                ]

            )

        )



        logger.info("Starting etcd server: [%s]", etcd_cmd)



        sock.close()

        sock_peer.close()

        self._etcd_proc = subprocess.Popen(etcd_cmd, close_fds=True, stderr=stderr)

        self._wait_for_ready(timeout)



    def get_client(self):

        

        return etcd.Client(

            host=self._host, port=self._port, version_prefix="/v2", read_timeout=10

        )



    def _wait_for_ready(self, timeout: int = 60) -> None:

        client = etcd.Client(

            host=f"{self._host}", port=self._port, version_prefix="/v2", read_timeout=5

        )

        max_time = time.time() + timeout



        while time.time() < max_time:

            if self._get_etcd_server_process().poll() is not None:

                                              

                exitcode = self._get_etcd_server_process().returncode

                raise RuntimeError(

                    f"Etcd server process exited with the code: {exitcode}"

                )

            try:

                logger.info("etcd server ready. version: %s", client.version)

                return

            except Exception:

                time.sleep(1)

        raise TimeoutError("Timed out waiting for etcd server to be ready!")



    def stop(self) -> None:

        

        logger.info("EtcdServer stop method called")

        stop_etcd(self._etcd_proc, self._base_data_dir)

