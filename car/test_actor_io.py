"""Checks for the parser that turns untrusted numeric edit text into weights."""
import unittest,numpy as np
from actor_io import SHAPES,apply
class EditLanguageTests(unittest.TestCase):
 def setUp(self):self.base={k:np.zeros(v,dtype=np.float64) for k,v in SHAPES.items()}
 def test_order_and_slice_broadcast(self):
  result,r=apply(self.base,'```edits\nactor_head.W[:,0:3] = 2\nactor_head.W[0,0:3] *= .5\nactor_head.b[0:3] = [1,2,3]\nactor_head.b[1] -= 4\n```')
  np.testing.assert_array_equal(result['actor_head.W'][0,:3],[1,1,1]);np.testing.assert_array_equal(result['actor_head.b'][:3],[1,-2,3]);self.assertEqual(r['total_changed'],387);self.assertFalse(self.base['actor_head.W'].any())
 def test_last_block_only(self):
  s,r=apply(self.base,'```edits\nactor_head.b[0] = 8\n```\n```edits\nactor_head.b[1] = 3\n```');self.assertEqual(s['actor_head.b'][0],0);self.assertEqual(s['actor_head.b'][1],3)
 def test_code_rejected(self):
  with self.assertRaises((ValueError,AssertionError)):apply(self.base,"```edits\nactor_head.b[0] = __import__('os').getpid()\n```")
 def test_bounds_and_shapes_rejected(self):
  for statement in ['embed.W[679,0] = 1','actor_head.b[0:3] = [1,2]','actor_head.b[-1] = 2']:
   with self.assertRaises((ValueError,AssertionError)):apply(self.base,'```edits\n'+statement+'\n```')
if __name__=='__main__':unittest.main()
