from typing import Union

from typing_extensions import assert_type, TypeAlias



from torch import randn, Tensor





                                                                                     

                                                         

                                                      



TENSOR, INT, FLOAT, BOOL = randn(3), 2, 1.5, True



 

           

 



assert_type(+TENSOR, Tensor)

assert_type(-TENSOR, Tensor)

assert_type(~TENSOR, Tensor)



 

                                 

 



             

assert_type(TENSOR == TENSOR, Tensor)

assert_type(TENSOR == BOOL, Tensor)

assert_type(BOOL == TENSOR, bool)                    

assert_type(TENSOR == INT, Tensor)

assert_type(INT == TENSOR, bool)                    

assert_type(TENSOR == FLOAT, Tensor)

assert_type(FLOAT == TENSOR, bool)                    



             

assert_type(TENSOR != TENSOR, Tensor)

assert_type(TENSOR != BOOL, Tensor)

assert_type(BOOL != TENSOR, bool)                    

assert_type(TENSOR != INT, Tensor)

assert_type(INT != TENSOR, bool)                    

assert_type(TENSOR != FLOAT, Tensor)

assert_type(FLOAT != TENSOR, bool)                    



            

assert_type(TENSOR < TENSOR, Tensor)

assert_type(TENSOR < BOOL, Tensor)

assert_type(BOOL < TENSOR, Tensor)

assert_type(TENSOR < INT, Tensor)

assert_type(INT < TENSOR, Tensor)

assert_type(TENSOR < FLOAT, Tensor)

assert_type(FLOAT < TENSOR, Tensor)



            

assert_type(TENSOR > TENSOR, Tensor)

assert_type(TENSOR > BOOL, Tensor)

assert_type(BOOL > TENSOR, Tensor)

assert_type(TENSOR > INT, Tensor)

assert_type(INT > TENSOR, Tensor)

assert_type(TENSOR > FLOAT, Tensor)

assert_type(FLOAT > TENSOR, Tensor)



             

assert_type(TENSOR <= TENSOR, Tensor)

assert_type(TENSOR <= BOOL, Tensor)

assert_type(BOOL <= TENSOR, Tensor)

assert_type(TENSOR <= INT, Tensor)

assert_type(INT <= TENSOR, Tensor)

assert_type(TENSOR <= FLOAT, Tensor)

assert_type(FLOAT <= TENSOR, Tensor)



             

assert_type(TENSOR >= TENSOR, Tensor)

assert_type(TENSOR >= BOOL, Tensor)

assert_type(BOOL >= TENSOR, Tensor)

assert_type(TENSOR >= INT, Tensor)

assert_type(INT >= TENSOR, Tensor)

assert_type(TENSOR >= FLOAT, Tensor)

assert_type(FLOAT >= TENSOR, Tensor)



 

                                                

 



            

assert_type(TENSOR + TENSOR, Tensor)

assert_type(TENSOR + BOOL, Tensor)

assert_type(BOOL + TENSOR, Tensor)

assert_type(TENSOR + INT, Tensor)

assert_type(INT + TENSOR, Tensor)

assert_type(TENSOR + FLOAT, Tensor)

assert_type(FLOAT + TENSOR, Tensor)



            

assert_type(TENSOR - TENSOR, Tensor)

assert_type(TENSOR - BOOL, Tensor)

assert_type(BOOL - TENSOR, Tensor)

assert_type(TENSOR - INT, Tensor)

assert_type(INT - TENSOR, Tensor)

assert_type(TENSOR - FLOAT, Tensor)

assert_type(FLOAT - TENSOR, Tensor)



            

assert_type(TENSOR * TENSOR, Tensor)

assert_type(TENSOR * BOOL, Tensor)

assert_type(BOOL * TENSOR, Tensor)

assert_type(TENSOR * INT, Tensor)

assert_type(INT * TENSOR, Tensor)

assert_type(TENSOR * FLOAT, Tensor)

assert_type(FLOAT * TENSOR, Tensor)



             

assert_type(TENSOR // TENSOR, Tensor)

assert_type(TENSOR // BOOL, Tensor)

assert_type(BOOL // TENSOR, Tensor)

assert_type(TENSOR // INT, Tensor)

assert_type(INT // TENSOR, Tensor)

assert_type(TENSOR // FLOAT, Tensor)

assert_type(FLOAT // TENSOR, Tensor)



            

assert_type(TENSOR / TENSOR, Tensor)

assert_type(TENSOR / BOOL, Tensor)

assert_type(BOOL / TENSOR, Tensor)

assert_type(TENSOR / INT, Tensor)

assert_type(INT / TENSOR, Tensor)

assert_type(TENSOR / FLOAT, Tensor)

assert_type(FLOAT / TENSOR, Tensor)



            

assert_type(TENSOR % TENSOR, Tensor)

assert_type(TENSOR % BOOL, Tensor)

assert_type(BOOL % TENSOR, Tensor)

assert_type(TENSOR % INT, Tensor)

assert_type(INT % TENSOR, Tensor)

assert_type(TENSOR % FLOAT, Tensor)

assert_type(FLOAT % TENSOR, Tensor)



             

assert_type(TENSOR**TENSOR, Tensor)

assert_type(TENSOR**BOOL, Tensor)

assert_type(BOOL**TENSOR, Tensor)

assert_type(TENSOR**INT, Tensor)

assert_type(INT**TENSOR, Tensor)

assert_type(TENSOR**FLOAT, Tensor)

assert_type(FLOAT**TENSOR, Tensor)



 

                       

 



            

assert_type(TENSOR @ TENSOR, Tensor)

assert_type(TENSOR @ BOOL, Tensor)                             

assert_type(BOOL @ TENSOR, Tensor)                          

assert_type(TENSOR @ INT, Tensor)                             

assert_type(INT @ TENSOR, Tensor)                          

assert_type(TENSOR @ FLOAT, Tensor)                             

assert_type(FLOAT @ TENSOR, Tensor)                          



 

                                           

 



             

assert_type(TENSOR << TENSOR, Tensor)

assert_type(TENSOR << BOOL, Tensor)

assert_type(BOOL << TENSOR, Tensor)

assert_type(TENSOR << INT, Tensor)

assert_type(INT << TENSOR, Tensor)

assert_type(TENSOR << FLOAT, Tensor)                             

assert_type(FLOAT << TENSOR, Tensor)                             



             

assert_type(TENSOR >> TENSOR, Tensor)

assert_type(TENSOR >> BOOL, Tensor)

assert_type(BOOL >> TENSOR, Tensor)

assert_type(TENSOR >> INT, Tensor)

assert_type(INT >> TENSOR, Tensor)

assert_type(TENSOR >> FLOAT, Tensor)                             

assert_type(FLOAT >> TENSOR, Tensor)                             



            

assert_type(TENSOR & TENSOR, Tensor)

assert_type(TENSOR & BOOL, Tensor)

assert_type(BOOL & TENSOR, Tensor)

assert_type(TENSOR & INT, Tensor)

assert_type(INT & TENSOR, Tensor)

assert_type(TENSOR & FLOAT, Tensor)                             

assert_type(FLOAT & TENSOR, Tensor)                          



            

assert_type(TENSOR | TENSOR, Tensor)

assert_type(TENSOR | BOOL, Tensor)

assert_type(BOOL | TENSOR, Tensor)

assert_type(TENSOR | INT, Tensor)

assert_type(INT | TENSOR, Tensor)

assert_type(TENSOR | FLOAT, Tensor)                             

assert_type(FLOAT | TENSOR, Tensor)                          



            

assert_type(TENSOR ^ TENSOR, Tensor)

assert_type(TENSOR ^ BOOL, Tensor)

assert_type(BOOL ^ TENSOR, Tensor)

assert_type(TENSOR ^ INT, Tensor)

assert_type(INT ^ TENSOR, Tensor)

assert_type(TENSOR ^ FLOAT, Tensor)                             

assert_type(FLOAT ^ TENSOR, Tensor)                          





NUMBER: TypeAlias = Union[int, float, bool]





class Binary:

    



    def __add__(self, other: NUMBER) -> "Binary":                          

        return self



    def __and__(self, other: NUMBER) -> "Binary":                          

        return self



    def __div__(self, other: NUMBER) -> "Binary":                          

        return self



    def __eq__(self, other: NUMBER) -> "Binary":                          

        return self



    def __floordiv__(self, other: NUMBER) -> "Binary":                          

        return self



    def __ge__(self, other: NUMBER) -> "Binary":                          

        return self



    def __gt__(self, other: NUMBER) -> "Binary":                          

        return self



    def __le__(self, other: NUMBER) -> "Binary":                          

        return self



    def __lshift__(self, other: NUMBER) -> "Binary":                          

        return self



    def __lt__(self, other: NUMBER) -> "Binary":                          

        return self



    def __mod__(self, other: NUMBER) -> "Binary":                          

        return self



    def __mul__(self, other: NUMBER) -> "Binary":                          

        return self



    def __ne__(self, other: NUMBER) -> "Binary":                          

        return self



    def __or__(self, other: NUMBER) -> "Binary":                          

        return self



    def __pow__(self, other: NUMBER) -> "Binary":                          

        return self



    def __radd__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rand__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rdiv__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rfloordiv__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rlshift__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rmod__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rmul__(self, other: NUMBER) -> "Binary":                          

        return self



    def __ror__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rpow__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rrshift__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rshift__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rsub__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rtruediv__(self, other: NUMBER) -> "Binary":                          

        return self



    def __rxor__(self, other: NUMBER) -> "Binary":                          

        return self



    def __sub__(self, other: NUMBER) -> "Binary":                          

        return self



    def __truediv__(self, other: NUMBER) -> "Binary":                          

        return self



    def __xor__(self, other: NUMBER) -> "Binary":                          

        return self





BINARY = Binary()



assert_type(BINARY + INT, Binary)

assert_type(BINARY & INT, Binary)

assert_type(BINARY / INT, Binary)

assert_type(BINARY == INT, Binary)

assert_type(BINARY // INT, Binary)

assert_type(BINARY >= INT, Binary)

assert_type(BINARY > INT, Binary)

assert_type(BINARY <= INT, Binary)

assert_type(BINARY << INT, Binary)

assert_type(BINARY < INT, Binary)

assert_type(BINARY % INT, Binary)

assert_type(BINARY * INT, Binary)

assert_type(BINARY != INT, Binary)

assert_type(BINARY | INT, Binary)

assert_type(BINARY**INT, Binary)

assert_type(BINARY >> INT, Binary)

assert_type(BINARY - INT, Binary)

assert_type(BINARY ^ INT, Binary)



assert_type(INT + BINARY, Binary)

assert_type(INT & BINARY, Binary)

assert_type(INT / BINARY, Binary)

assert_type(INT == BINARY, bool)

assert_type(INT // BINARY, Binary)

assert_type(INT >= BINARY, Binary)

assert_type(INT > BINARY, Binary)

assert_type(INT <= BINARY, Binary)

assert_type(INT << BINARY, Binary)

assert_type(INT < BINARY, Binary)

assert_type(INT % BINARY, Binary)

assert_type(INT * BINARY, Binary)

assert_type(INT != BINARY, bool)

assert_type(INT | BINARY, Binary)

assert_type(INT**BINARY, Binary)

assert_type(INT >> BINARY, Binary)

assert_type(INT - BINARY, Binary)

assert_type(INT ^ BINARY, Binary)



assert_type(BINARY + FLOAT, Binary)

assert_type(BINARY & FLOAT, Binary)

assert_type(BINARY / FLOAT, Binary)

assert_type(BINARY == FLOAT, Binary)

assert_type(BINARY // FLOAT, Binary)

assert_type(BINARY >= FLOAT, Binary)

assert_type(BINARY > FLOAT, Binary)

assert_type(BINARY <= FLOAT, Binary)

assert_type(BINARY << FLOAT, Binary)

assert_type(BINARY < FLOAT, Binary)

assert_type(BINARY % FLOAT, Binary)

assert_type(BINARY * FLOAT, Binary)

assert_type(BINARY != FLOAT, Binary)

assert_type(BINARY | FLOAT, Binary)

assert_type(BINARY**FLOAT, Binary)

assert_type(BINARY >> FLOAT, Binary)

assert_type(BINARY - FLOAT, Binary)

assert_type(BINARY ^ FLOAT, Binary)



assert_type(FLOAT + BINARY, Binary)

assert_type(FLOAT & BINARY, Binary)

assert_type(FLOAT / BINARY, Binary)

assert_type(FLOAT == BINARY, bool)

assert_type(FLOAT // BINARY, Binary)

assert_type(FLOAT >= BINARY, Binary)

assert_type(FLOAT > BINARY, Binary)

assert_type(FLOAT <= BINARY, Binary)

assert_type(FLOAT << BINARY, Binary)

assert_type(FLOAT < BINARY, Binary)

assert_type(FLOAT % BINARY, Binary)

assert_type(FLOAT * BINARY, Binary)

assert_type(FLOAT != BINARY, bool)

assert_type(FLOAT | BINARY, Binary)

assert_type(FLOAT**BINARY, Binary)

assert_type(FLOAT >> BINARY, Binary)

assert_type(FLOAT - BINARY, Binary)

assert_type(FLOAT ^ BINARY, Binary)



assert_type(BINARY + BOOL, Binary)

assert_type(BINARY & BOOL, Binary)

assert_type(BINARY / BOOL, Binary)

assert_type(BINARY == BOOL, Binary)

assert_type(BINARY // BOOL, Binary)

assert_type(BINARY >= BOOL, Binary)

assert_type(BINARY > BOOL, Binary)

assert_type(BINARY <= BOOL, Binary)

assert_type(BINARY << BOOL, Binary)

assert_type(BINARY < BOOL, Binary)

assert_type(BINARY % BOOL, Binary)

assert_type(BINARY * BOOL, Binary)

assert_type(BINARY != BOOL, Binary)

assert_type(BINARY | BOOL, Binary)

assert_type(BINARY**BOOL, Binary)

assert_type(BINARY >> BOOL, Binary)

assert_type(BINARY - BOOL, Binary)

assert_type(BINARY ^ BOOL, Binary)



assert_type(BOOL + BINARY, Binary)

assert_type(BOOL & BINARY, Binary)

assert_type(BOOL / BINARY, Binary)

assert_type(BOOL == BINARY, bool)

assert_type(BOOL // BINARY, Binary)

assert_type(BOOL >= BINARY, Binary)

assert_type(BOOL > BINARY, Binary)

assert_type(BOOL <= BINARY, Binary)

assert_type(BOOL << BINARY, Binary)

assert_type(BOOL < BINARY, Binary)

assert_type(BOOL % BINARY, Binary)

assert_type(BOOL * BINARY, Binary)

assert_type(BOOL != BINARY, bool)

assert_type(BOOL | BINARY, Binary)

assert_type(BOOL**BINARY, Binary)

assert_type(BOOL >> BINARY, Binary)

assert_type(BOOL - BINARY, Binary)

assert_type(BOOL ^ BINARY, Binary)

