import numpy as np
import os
from collections import Counter

class Point():
    def __init__(self,x,y,z):
        self.pos = [x,y,z]
    
    @property
    def x(self):
        return self.pos[0]

    @property
    def y(self):
        return self.pos[1]
    
    @property
    def z(self):
        return self.pos[2]
    
    def transform(self,A):
        self.pos = np.dot(A,np.array(self.pos))
        return 

    def write(self,f):
        f.write(self.__str__())

    def __getitem__(self, key):
        return self.pos[key]

    def __setitem__(self, key, value):
        self.pos[key] = value

    def __str__(self):
        return f'({self.x:12.7g} {self.y:12.7g} {self.z:12.7g})'
    
    def __add__(self,other):
        self.pos[0] += other[0]
        self.pos[1] += other[1]
        self.pos[2] += other[2]
        return self

    def __eq__(self, other):
        tol = 1e-10
        if np.abs(self.x-other.x) < tol and np.abs(self.y-other.y) < tol and np.abs(self.z-other.z) < tol:
            return True
        return False

class Face():
    def __init__(self):
        self.vInd = []
        # The vertex index vInd refers to the block point list -- block.points
        # If set to false it refers to the external list
        self._block_local_point_list = True

    def __str__(self):
        str = "("
        for i in range(len(self.vInd)):
            str += f"{self.vInd[i]:d} "
        str += ")"
        return str

    def write(self,f):
        f.write("(")
        for i in range(len(self.vInd)):
            f.write(f"{self.vInd[i]:d} ")
        f.write(")")
    
    def __eq__(self, other):
        return (
            Counter(self.vInd) == Counter(other.vInd) 
            and self._block_local_point_list == other._block_local_point_list)

    def __hash__(self):
        return hash((tuple(sorted(self.vInd)), self._block_local_point_list))

class Arc():
    """Connects two vertices with an arc"""
    def __init__(self):
        self.vInd0 = -1
        self.vInd1 = -1
        self.midPoint = Point(0,0,0)
    
    def __eq__(self, other):
        return {self.vInd0, self.vInd1} == {other.vInd0, other.vInd1}

    def __hash__(self):
        return hash(frozenset((self.vInd0,self.vInd1)))
    
    def write(self,f):
        f.write(f"\tarc {self.vInd0:5d} {self.vInd1:5d} {self.midPoint}\n")



class Block():
    def __init__(self):
        self.points = []
        self.vInd = []
        self.faces = [Face() for _ in range(6)]
        self.nCells = [10,10,10]
        self.boundaryPatchID = [-2 for _ in range(6)] # -2 is unset; -1 is internal

    # Updates the face list to the external point list
    def update_faces(self):
        for face in self.faces:
            if face._block_local_point_list:
                for i in range(len(face.vInd)):
                    face.vInd[i] = self.vInd[face.vInd[i]]
                face._block_local_point_list = False


    def write(self,f):
        f.write("hex (")
        for v in self.vInd:
            f.write(f'{v:g} ')
        f.write(") (")
        for cells in self.nCells:
            f.write(f'{cells:g} ')
        f.write(") simpleGrading (1 1 1)\n")

    def edges(self):
        return []


class Cylinder(Block):

    def _genBlock(self):
        # Generate the vertices
        # Note: the vertices always start from the x,z, plane
        #       of the block local coordinate system
        for z,rIn,rOut in zip([0,self.L],[self.r1In,self.r2In],[self.r1,self.r2]):
            self.points.append(
                Point(
                    np.cos(self.alpha1)*rIn,
                    -1.0*np.sin(self.alpha1)*rIn,
                    z)
                )

            self.points.append(
                Point(
                    np.cos(self.alpha2)*rIn,
                    -1.0*np.sin(self.alpha2)*rIn,
                    z)
                )
            
            self.points.append(
                Point(
                    np.cos(self.alpha2)*rOut,
                    -1.0*np.sin(self.alpha2)*rOut,
                    z)
                )
            
            self.points.append(
                Point(
                    np.cos(self.alpha1)*rOut,
                    -1.0*np.sin(self.alpha1)*rOut,
                    z)
                )

        self.vInd = [0,1,2,3,4,5,6,7]

        # Generate the faces
        self.faces[0].vInd = [0,1,2,3]
        self.faces[1].vInd = [7,6,5,4]
        self.faces[2].vInd = [1,5,6,2]
        self.faces[3].vInd = [2,6,7,3]
        self.faces[4].vInd = [0,3,7,4]
        self.faces[5].vInd = [0,4,5,1]

        transformPoints(self.points,self.origin,self.axis)


    def _genEdges(self):
        midAngle = 0.5*(self.alpha1 + self.alpha2)
        self._edges = []
        for vInd0,vInd1,r,z in zip([0,4,3,7],[1,5,2,6],[self.r1In,self.r2In,self.r1,self.r2],[0,self.L,0,self.L]):
            self._edges.append(Arc())
            self._edges[-1].vInd0 = self.vInd[vInd0]
            self._edges[-1].vInd1 = self.vInd[vInd1]
            self._edges[-1].midPoint = Point(
                        np.cos(midAngle)*r,
                        -1.0*np.sin(midAngle)*r,
                        z)
            transformPoints(self._edges[-1].midPoint,self.origin,self.axis)


    def __init__(self,origin,axis,L,r1,r2,r1In,r2In,alpha1,alpha2):
        super().__init__()
        self.origin = origin
        self.axis = axis
        self.L = L
        self.r1 = r1
        self.r2 = r2
        self.r1In = r1In
        self.r2In = r2In
        self.alpha1 = np.pi*alpha1/180.0
        self.alpha2 = np.pi*alpha2/180.0

        self._edges = []

        self._genBlock()

    def setNeighbor(self,faceId,blockId):
        self.faceNeighbor[faceId] = blockId

    @property
    def edges(self):
        self._genEdges()
        return self._edges


class IdSet:
    def __init__(self):
        self._ids = {}
        self._counter = 0

    def getOrAdd(self, key):
        if key not in self._ids:
            self._ids[key] = self._counter
            self._counter += 1
        return self._ids[key]

    def get(self,key):
        return self._ids[key]

    def __repr__(self):
        return repr(self._ids)
    
    def __iter__(self):
        """Make the class iterable over keys."""
        return iter(self._ids)

    def __len__(self):
        """Optional: allow len(mySet) to return number of keys."""
        return len(self._ids)



class BBox():
    """Defines a bounding box in space by defining two points"""

    def _pointInBox(self,point: Point):
        """Checks if the point is in the box"""

        if (
                point.x > self.p1.x and point.x < self.p2.x 
            and point.y > self.p1.y and point.y < self.p2.y
            and point.z > self.p1.z and point.z < self.p2.z
        ):
            return True
        else:
            return False

    def __init__(self):
        self.p1 = Point(0,0,0)
        self.p2 = Point(0,0,0)
        return
    
    def update(self,p1,p2):
        for i in range(3):
            self.p1[i] = min(p1[i],p2[i])
            self.p2[i] = max(p1[i],p2[i])

    def contains(self,face,points):
        """Check if the face is within the boundary box"""

        # If all points of the face are in the box
        faceInBBox = True
        for i in face.vInd:
            p = points[i]
            if not self._pointInBox(p):
                faceInBBox = False
                break
        return faceInBBox
    

# ==============================================================================
# Functions 
# ==============================================================================

def transformPoints(Points,origin,axis):
    # Rotate the coordinate system
    A = np.array([[1,0,0],[0,1,0],[0,0,1]])
    if axis == "x":
        A = np.array([[0,0,1],[0,1,0],[-1,0,0]])
    if axis == "y":
        A = np.array([[1,0,0],[0,0,1],[0,-1,0]])
    if isinstance(Points,list):
        for i in range(len(Points)):
            Points[i].transform(A)
            Points[i] = Points[i] + origin
    else:
        Points.transform(A)
        Points = Points + origin


def mergePointList(points,block):
    # Check if vertices overlap with existing points
    for i in range(8):
        foundPoint = False
        nPoints = len(points)
        for j in range(nPoints):
            if block.points[i] == points[j]:
                block.vInd[i] = j
                foundPoint = True
                break
        if not foundPoint:
            points.append(block.points[i])
            block.vInd[i] = len(points)-1
    block.update_faces()


def mergeEdges(Blocks):
    edge_set =set()
    for block in Blocks:
        edges = block.edges
        for e in edges:
            edge_set.add(e)
    
    edge_list = []
    for e in edge_set:
        edge_list.append(e)
    return edge_list


def mergeBlocks(blocks,points):
    face_set = {}
    for block in blocks:
        mergePointList(points,block)
        for face in block.faces:
            if face in face_set:
                face_set[face] += 1
            else:
                face_set[face] = 1

    for block in blocks:
        # Loop over all the faces
        for face_id in range(len(block.faces)):
            # If more than one block has the same face, it is an internal face
            face = block.faces[face_id]
            if face_set[face] > 1:
                block.boundaryPatchID[face_id] = -1


        

    

def setBoundary(boundary_id: IdSet,blocks,points,patch_name,**kwargs):
    """Set the boundary of the blocks"""

    # Select type of boundary selection
    # Each type defines a boundaryVolume, adding all block faces in that
    # volume to the boundary.
    bVol = BBox()
    if "box" in kwargs:
        bVol.update(kwargs['box'][0],kwargs['box'][1])
    
    # Loop over all blocks and faces
    for block in blocks:
        for face_id in range(len(block.faces)):
            face = block.faces[face_id]
            if block.boundaryPatchID[face_id] != -1 and bVol.contains(face,points):
                block.boundaryPatchID[face_id] = boundary_id.getOrAdd(patch_name)



def writeOpenFOAMHeader(f):
    f.write("/*--------------------------------*- C++ -*----------------------------------*\\ \n")
    f.write("| =========                 |                                                 | \n")
    f.write("| \\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           | \n")
    f.write("|  \\\    /   O peration     | Version:  v2406                                 | \n")
    f.write("|   \\\  /    A nd           | Website:  www.openfoam.com                      | \n")
    f.write("|    \\\/     M anipulation  |                                                 | \n")
    f.write("\*---------------------------------------------------------------------------*/ \n")
    f.write("FoamFile    \n")
    f.write("{ \n")
    f.write("    version     2.0; \n")
    f.write("    format      ascii; \n")
    f.write("    class       dictionary; \n")
    f.write("    object      blockMeshDict; \n")
    f.write("} \n")
    f.write("// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * // \n")


def writeBlockMeshFile(points,blocks,edges,boundary_set: IdSet,**kwargs):

    filePath = './'
    if "filePath" in kwargs:
        filePath = kwargs['filePath']


    with open(os.path.join(filePath,"blockMeshDict"),"w") as f:
        writeOpenFOAMHeader(f)
        
        f.write("scale 0.001;\n")

        # Write the points
        f.write("vertices\n(\n")
        for p in points:
            f.write("\t")
            p.write(f)
            f.write("\n")
        f.write(");\n")
        
        f.write("\nblocks\n(\n")
        for b in blocks:
            f.write("\t")
            b.write(f)
        f.write(");\n")


        f.write("edges\n")
        f.write("(\n")
        for e in edges:
            e.write(f)
        f.write(");\n")

        f.write("boundary\n")
        f.write("(\n")
        for boundary_patch_name in boundary_set:
            boundary_patch_id = boundary_set.get(boundary_patch_name)
            f.write(f'\t{boundary_patch_name}\n')
            f.write("\t{\n")
            f.write("\t\ttype\tpatch;\n")
            f.write("\t\tfaces\n")
            f.write("\t\t(\n")
            for block in blocks:
                for i in range(len(block.boundaryPatchID)):
                    if block.boundaryPatchID[i] == boundary_patch_id:
                        f.write(f'\t\t\t{block.faces[i]}\n')
            f.write("\t\t);\n")                        
            f.write("\t}\n")
        f.write(");\n")

        f.write("\n")


    