                                    

                              



            

              



                  

                                                                                          



import sys

import torch

import torch._dynamo.test_case

import unittest

from torch._dynamo.test_case import CPythonTestCase

from torch.testing._internal.common_utils import run_tests



__TestCase = CPythonTestCase





                            

import sys

import importlib.abc



redirect_imports = (

    "test.mapping_tests",

    "test.typinganndata",

    "test.test_grammar",

    "test.test_math",

    "test.test_iter",

    "test.typinganndata.ann_module",

)



class RedirectImportFinder(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path, target=None):

                                                    

        if fullname in redirect_imports:

            try:

                                                         

                name = fullname.removeprefix("test.")

                r = importlib.import_module(name)

                                                    

                sys.modules[fullname] = r

                                                            

                return importlib.util.find_spec(name)

            except ImportError:

                return None

        return None



                                        

sys.meta_path.insert(0, RedirectImportFinder())





                                  



import sys

import textwrap

import list_tests

from test.support import cpython_only

from test.support.script_helper import assert_python_ok

import pickle

import unittest



class ListTest(list_tests.CommonTest):

    type2test = list



    def test_basic(self):

        self.assertEqual(list([]), [])

        l0_3 = [0, 1, 2, 3]

        l0_3_bis = list(l0_3)

        self.assertEqual(l0_3, l0_3_bis)

        self.assertTrue(l0_3 is not l0_3_bis)

        self.assertEqual(list(()), [])

        self.assertEqual(list((0, 1, 2, 3)), [0, 1, 2, 3])

        self.assertEqual(list(''), [])

        self.assertEqual(list('spam'), ['s', 'p', 'a', 'm'])

        self.assertEqual(list(x for x in range(10) if x % 2),

                         [1, 3, 5, 7, 9])



        if sys.maxsize == 0x7fffffff:

                                                                   

                                                                             

                             

                                             

                                                                     

                                                                        

                                                                      

                    

             

                                                                        

                                                                          

                                     

            self.assertRaises(MemoryError, list, range(sys.maxsize // 2))



                                               

        x = []

        x.extend(-y for y in x)

        self.assertEqual(x, [])



    def test_keyword_args(self):

        with self.assertRaisesRegex(TypeError, 'keyword argument'):

            list(sequence=[])



    def test_keywords_in_subclass(self):

        with torch._dynamo.set_fullgraph(fullgraph=False):

            class subclass(list):

                pass

        u = subclass([1, 2])

        self.assertIs(type(u), subclass)

        self.assertEqual(list(u), [1, 2])

        with self.assertRaises(TypeError):

            subclass(sequence=())



        with torch._dynamo.set_fullgraph(fullgraph=False):

            class subclass_with_init(list):

                def __init__(self, seq, newarg=None):

                    super().__init__(seq)

                    self.newarg = newarg

        u = subclass_with_init([1, 2], newarg=3)

        self.assertIs(type(u), subclass_with_init)

        self.assertEqual(list(u), [1, 2])

        self.assertEqual(u.newarg, 3)



        with torch._dynamo.set_fullgraph(fullgraph=False):

            class subclass_with_new(list):

                def __new__(cls, seq, newarg=None):

                    self = super().__new__(cls, seq)

                    self.newarg = newarg

                    return self

        u = subclass_with_new([1, 2], newarg=3)

        self.assertIs(type(u), subclass_with_new)

        self.assertEqual(list(u), [1, 2])

        self.assertEqual(u.newarg, 3)



    def test_truth(self):

        super().test_truth()

        self.assertTrue(not [])

        self.assertTrue([42])



    def test_identity(self):

        self.assertTrue([] is not [])



    def test_len(self):

        super().test_len()

        self.assertEqual(len([]), 0)

        self.assertEqual(len([0]), 1)

        self.assertEqual(len([0, 1, 2]), 3)



    def test_overflow(self):

        lst = [4, 5, 6, 7]

        n = int((sys.maxsize*2+2) // len(lst))

        def mul(a, b): return a * b

        def imul(a, b): a *= b

        self.assertRaises((MemoryError, OverflowError), mul, lst, n)

        self.assertRaises((MemoryError, OverflowError), imul, lst, n)



    def test_empty_slice(self):

        x = []

        x[:] = x

        self.assertEqual(x, [])



    def test_list_resize_overflow(self):

                                                                   

                                

        lst = [0] * 65

        del lst[1:]

        self.assertEqual(len(lst), 1)



        size = sys.maxsize

        with self.assertRaises((MemoryError, OverflowError)):

            lst * size

        with self.assertRaises((MemoryError, OverflowError)):

            lst *= size



    def test_repr_mutate(self):

        with torch._dynamo.set_fullgraph(fullgraph=False):

            class Obj:

                @staticmethod

                def __repr__():

                    try:

                        mylist.pop()

                    except IndexError:

                        pass

                    return 'obj'



        mylist = [Obj() for _ in range(5)]

        self.assertEqual(repr(mylist), '[obj, obj, obj]')



    def test_repr_large(self):

                                              

        def check(n):

            l = [0] * n

            s = repr(l)

            self.assertEqual(s,

                '[' + ', '.join(['0'] * n) + ']')

        check(10)                                

        check(1000000)



    def test_iterator_pickle(self):

        orig = self.type2test([4, 5, 6, 7])

        data = [10, 11, 12, 13, 14, 15]

        for proto in range(pickle.HIGHEST_PROTOCOL + 1):

                              

            itorig = iter(orig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(type(it), type(itorig))

            self.assertEqual(list(it), data)



                              

            next(itorig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(type(it), type(itorig))

            self.assertEqual(list(it), data[1:])



                            

            for i in range(1, len(orig)):

                next(itorig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(type(it), type(itorig))

            self.assertEqual(list(it), data[len(orig):])



                                

            self.assertRaises(StopIteration, next, itorig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(list(it), [])



    def test_reversed_pickle(self):

        orig = self.type2test([4, 5, 6, 7])

        data = [10, 11, 12, 13, 14, 15]

        for proto in range(pickle.HIGHEST_PROTOCOL + 1):

                              

            itorig = reversed(orig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(type(it), type(itorig))

            self.assertEqual(list(it), data[len(orig)-1::-1])



                              

            next(itorig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(type(it), type(itorig))

            self.assertEqual(list(it), data[len(orig)-2::-1])



                            

            for i in range(1, len(orig)):

                next(itorig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(type(it), type(itorig))

            self.assertEqual(list(it), [])



                                

            self.assertRaises(StopIteration, next, itorig)

            d = pickle.dumps((itorig, orig), proto)

            it, a = pickle.loads(d)

            a[:] = data

            self.assertEqual(list(it), [])



    def test_step_overflow(self):

        a = [0, 1, 2, 3, 4]

        a[1::sys.maxsize] = [0]

        self.assertEqual(a[3::sys.maxsize], [3])



    def test_no_comdat_folding(self):

                                                                        

                                                                      

                             

        with torch._dynamo.set_fullgraph(fullgraph=False):

            class L(list): pass

        with self.assertRaises(TypeError):

            (3,) + L([1,2])



    def test_equal_operator_modifying_operand(self):

                                                              

        with torch._dynamo.set_fullgraph(fullgraph=False):

            class X:

                def __eq__(self,other) :

                    list2.clear()

                    return NotImplemented



            class Y:

                def __eq__(self, other):

                    list1.clear()

                    return NotImplemented



            class Z:

                def __eq__(self, other):

                    list3.clear()

                    return NotImplemented



        list1 = [X()]

        list2 = [Y()]

        self.assertTrue(list1 == list2)



        list3 = [Z()]

        list4 = [1]

        self.assertFalse(list3 == list4)



    def test_lt_operator_modifying_operand(self):

        with torch._dynamo.set_fullgraph(fullgraph=False):

                           

            class evil:

                def __lt__(self, other):

                    other.clear()

                    return NotImplemented



        a = [[evil()]]

        with self.assertRaises(TypeError):

            a[0] < a



    def test_list_index_modifing_operand(self):

        with torch._dynamo.set_fullgraph(fullgraph=False):

                           

            class evil:

                def __init__(self, lst):

                    self.lst = lst

                def __iter__(self):

                    yield from self.lst

                    self.lst.clear()



        lst = list(range(5))

        operand = evil(lst)

        with self.assertRaises(ValueError):

            lst[::-1] = operand



    @cpython_only

    def test_preallocation(self):

        iterable = [0] * 10

        iter_size = sys.getsizeof(iterable)



        self.assertEqual(iter_size, sys.getsizeof(list([0] * 10)))

        self.assertEqual(iter_size, sys.getsizeof(list(range(10))))



    def test_count_index_remove_crashes(self):

                                                                        

                                                                  

                                     

        with torch._dynamo.set_fullgraph(fullgraph=False):

            class X:

                def __eq__(self, other):

                    lst.clear()

                    return NotImplemented



        lst = [X()]

        with self.assertRaises(ValueError):

            lst.index(lst)



        with torch._dynamo.set_fullgraph(fullgraph=False):

            class L(list):

                def __eq__(self, other):

                    str(other)

                    return NotImplemented



        lst = L([X()])

        lst.count(lst)



        lst = L([X()])

        with self.assertRaises(ValueError):

            lst.remove(lst)



                                                                        

                                                                    

        lst = [X(), X()]

        3 in lst

        lst = [X(), X()]

        X() in lst



    def test_tier2_invalidates_iterator(self):

                   

        for _ in range(100):

            a = [1, 2, 3]

            it = iter(a)

            for _ in it:

                pass

            a.append(4)

            self.assertEqual(list(it), [])



    @unittest.skip("Fails on python <=3.13.2 and passes on >=3.13.3")

    def test_deopt_from_append_list(self):

                                              

                                                       

        code = textwrap.dedent("""
            l = []
            def lappend(l, x, y):
                l.append((x, y))
            for x in range(3):
                lappend(l, None, None)
            try:
                lappend(list, None, None)
            except TypeError:
                pass
            else:
                raise AssertionError
        """)



        rc, _, _ = assert_python_ok("-c", code)

        self.assertEqual(rc, 0)



if __name__ == "__main__":

    run_tests()

