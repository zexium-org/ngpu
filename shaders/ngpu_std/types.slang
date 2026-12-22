
implementing ngpu_std;


public struct DispatchShape {
    public uint x;
    public uint y;
    public uint z;
};


public struct Particle2D {
    public float2 position;
    public float2 velocity;
};

public struct Particle3D {
    public float3 position;
    public float3 velocity;
    public float age;
    public float lifetime;
};


public struct FrameUniforms {
    public float time;
    public float delta_time;
    public uint frame;
    public uint _pad;
};


public struct Transform2D {
    public float2 position;
    public float rotation;
    public float2 scale;
    public float _pad;
};
