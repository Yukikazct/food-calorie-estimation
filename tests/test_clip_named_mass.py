import unittest

import numpy as np

from foodcal.clip_named_mass import build_model, neighbors_for, normalize_name, predict_batch, scene_signature, unit


class ClipNamedMassTests(unittest.TestCase):
    def test_nonfood_markers_do_not_acquire_portions(self):
        self.assertEqual(normalize_name("  Fresh   RED berries "), "fresh red berries")
        for invalid in ("plate only","deprecated"," ","123",None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_name(invalid)

    def test_quadrants_keep_their_image_and_position(self):
        tokens=np.zeros((2,65,384),dtype=np.float32)
        for i in range(2):
            tokens[i,0,i]=1
            grid=tokens[i,1:].reshape(8,8,384)
            for row in range(2):
                for col in range(2):
                    grid[4*row:4*row+4,4*col:4*col+4,4+8*i+2*row+col]=1
        out=scene_signature(tokens).reshape(2,5,384)
        self.assertEqual(out[0].argmax(axis=1).tolist(),[0,4,5,6,7])
        self.assertEqual(out[1].argmax(axis=1).tolist(),[1,12,13,14,15])
        np.testing.assert_allclose(out[0],scene_signature(tokens[:1]).reshape(5,384))

    def test_unseen_name_uses_only_fit_names_and_stays_independent_of_other_queries(self):
        # Small synthetic records guard code behavior only.
        rng=np.random.default_rng(19)
        names=[f"test food {i:02d}" for i in range(17)]
        emb=unit(rng.standard_normal((17,40)))
        scenes=unit(rng.standard_normal((26,35)))
        observations=[(i,n,float(2+i+j)) for i in range(24) for j,n in enumerate(names[:16]) if (i+j)%3==0]
        model=build_model(scenes[:24],names,emb,observations,[str(i//3) for i in range(24)],[str(i) for i in range(24)])
        self.assertNotIn(names[-1],model["names"])
        look,weight,_=neighbors_for(names[-1],emb[-1],model)
        self.assertEqual(len(look),4)
        self.assertAlmostEqual(float(weight.sum()),1,places=5)
        self.assertTrue(all(model["names"][i]!=names[-1] for i in look))
        known,_,_=neighbors_for(names[1],emb[1],model)
        self.assertEqual(model["names"][known].tolist(),[names[1]])
        only=predict_batch(model,scenes[24:],names,emb,[(1,16)])
        mixed=predict_batch(model,scenes[24:],names,emb,[(0,1),(1,16),(0,2)])
        self.assertTrue(np.isnan(only["closed_name_median"][0]))
        for method in ("global_median","semantic_prior","image_neighbors","shared_ridge","fixed_blend"):
            self.assertAlmostEqual(only[method][0],mixed[method][1],places=4)
        self.assertAlmostEqual(only["fixed_blend"][0],.5*(only["image_neighbors"][0]+only["shared_ridge"][0]))


if __name__=="__main__":
    unittest.main()
