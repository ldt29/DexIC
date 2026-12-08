"""Original body FK/soles plus untouched Inspire finger channels.
Wrist geometry is verified; fingertip force closure is not inferred.
"""
from robot_reference import MujocoGeometry
class CarryGeometry:
 def __init__(self,xml,names):
  self.core=MujocoGeometry(xml,names[:29]);self.model=self.core.model;self.names=names
 def __call__(self,q):return self.core(q[:,:36])
