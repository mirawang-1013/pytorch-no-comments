                          

                                                  

                      

 

                                                                       

                                                         



import binascii

from base64 import b64decode, b64encode

from typing import cast, Optional



import urllib3.exceptions                        





try:

    import etcd                        

except ModuleNotFoundError:

    from . import _etcd_stub as etcd



from torch.distributed import Store



from .api import RendezvousConnectionError, RendezvousParameters, RendezvousStateError

from .dynamic_rendezvous import RendezvousBackend, Token

from .etcd_store import EtcdStore

from .utils import parse_rendezvous_endpoint





class EtcdRendezvousBackend(RendezvousBackend):

    



    _DEFAULT_TTL = 7200           



    _client: etcd.Client

    _key: str

    _ttl: int



    def __init__(

        self,

        client: etcd.Client,

        run_id: str,

        key_prefix: Optional[str] = None,

        ttl: Optional[int] = None,

    ) -> None:

        if not run_id:

            raise ValueError("The run id must be a non-empty string.")



        self._client = client



        if key_prefix:

            self._key = key_prefix + "/" + run_id

        else:

            self._key = run_id



        if ttl and ttl > 0:

            self._ttl = ttl

        else:

            self._ttl = self._DEFAULT_TTL



    @property

    def name(self) -> str:

        

        return "etcd-v2"



    def get_state(self) -> Optional[tuple[bytes, Token]]:

        

        try:

            result = self._client.read(self._key)

        except etcd.EtcdKeyNotFound:

            return None

        except (etcd.EtcdException, urllib3.exceptions.TimeoutError) as exc:

            raise RendezvousConnectionError(

                "The connection to etcd has failed. See inner exception for details."

            ) from exc



        return self._decode_state(result)



    def set_state(

        self, state: bytes, token: Optional[Token] = None

    ) -> Optional[tuple[bytes, Token, bool]]:

        

        base64_state = b64encode(state).decode()



        kwargs = {}



        def get_state():

            result = self.get_state()

            if result is not None:

                tmp = *result, False

                                                                       

                             

                return tmp

            return None



        if token:

            try:

                token = int(token)

            except ValueError:

                return get_state()



        if token:

            kwargs["prevIndex"] = token

        else:

            kwargs["prevExist"] = False



        try:

            result = self._client.write(self._key, base64_state, self._ttl, **kwargs)

        except (etcd.EtcdAlreadyExist, etcd.EtcdCompareFailed):

            result = None

        except (etcd.EtcdException, urllib3.exceptions.TimeoutError) as exc:

            raise RendezvousConnectionError(

                "The connection to etcd has failed. See inner exception for details."

            ) from exc



        if result is None:

            return get_state()



        tmp = *self._decode_state(result), True

        return tmp



    def _decode_state(self, result: etcd.EtcdResult) -> tuple[bytes, Token]:

        base64_state = result.value.encode()



        try:

            state = b64decode(base64_state)

        except binascii.Error as exc:

            raise RendezvousStateError(

                "The state object is corrupt. See inner exception for details."

            ) from exc



        return state, result.modifiedIndex





def _create_etcd_client(params: RendezvousParameters) -> etcd.Client:

    host, port = parse_rendezvous_endpoint(params.endpoint, default_port=2379)



                 

    read_timeout = cast(int, params.get_as_int("read_timeout", 60))

    if read_timeout <= 0:

        raise ValueError("The read timeout must be a positive integer.")



                                

    protocol = params.get("protocol", "http").strip().lower()

    if protocol != "http" and protocol != "https":

        raise ValueError("The protocol must be HTTP or HTTPS.")



                                

    ssl_cert = params.get("ssl_cert")

    if ssl_cert:

        ssl_cert_key = params.get("ssl_cert_key")

        if ssl_cert_key:

                                                                               

                                  

            ssl_cert = (ssl_cert, ssl_cert_key)



                          

    ca_cert = params.get("ca_cert")



    try:

        return etcd.Client(

            host,

            port,

            read_timeout=read_timeout,

            protocol=protocol,

            cert=ssl_cert,

            ca_cert=ca_cert,

            allow_reconnect=True,

        )

    except (etcd.EtcdException, urllib3.exceptions.TimeoutError) as exc:

        raise RendezvousConnectionError(

            "The connection to etcd has failed. See inner exception for details."

        ) from exc





def create_backend(params: RendezvousParameters) -> tuple[EtcdRendezvousBackend, Store]:

    

    client = _create_etcd_client(params)



    backend = EtcdRendezvousBackend(

        client, params.run_id, key_prefix="/torch/elastic/rendezvous"

    )



    store = EtcdStore(client, "/torch/elastic/store")



    return backend, store

