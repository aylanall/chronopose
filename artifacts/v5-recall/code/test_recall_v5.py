import unittest
import numpy as np
import torch
from scripts.research_recall_v5 import EventAware,event_targets,pool,augment,batch_loss


class EventAwareTests(unittest.TestCase):
    def test_onset_targets_and_unobserved(self):
        r=dict(t=np.arange(12)/10,y=np.array([0,0,1,1,2,-100,2,2,2,2,0,0]),
               fall_events=[(.2,.4)])
        e=event_targets(r,tail=.3)
        np.testing.assert_array_equal(e,[0,0,1,1,1,-1,1,1,0,0,0,0])

    def test_causal_predictions(self):
        model=EventAware().eval()
        x=torch.randn(2,20,159)
        y=x.clone()
        y[:,11:]*=10
        with torch.no_grad():
            a,b=model(x),model(y)
        torch.testing.assert_close(a[:,:11],b[:,:11],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(a.exp().sum(-1),torch.ones(2,20),atol=1e-6,rtol=1e-5)

    def test_masking_and_optimizer_loss(self):
        t=np.arange(20)/10
        r=dict(x=np.ones((20,159),np.float32),t=t,ids=np.ones(20,int),
               visible=np.ones(20,bool),y=np.array([0]*8+[1]*4+[2]*8),
               fall_events=[(.8,1.2)])
        data=pool([r])
        self.assertEqual(int((data[1]>=0).sum()),20)
        self.assertEqual(int((data[2]>=0).sum()),20)
        a=augment(data[0])
        self.assertTrue(torch.equal(a[...,[73,74,79,80]],data[0][...,[73,74,79,80]]))
        model=EventAware()
        loss=batch_loss(model,data,np.array([0]),torch.device("cpu"))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.event_head.weight.grad)


if __name__=="__main__":
    unittest.main()
