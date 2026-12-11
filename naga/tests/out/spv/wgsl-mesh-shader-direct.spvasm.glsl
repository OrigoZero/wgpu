/////////////////////////////////////
// Entry point: "ms_direct" (mesh) //
/////////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 64, max_primitives = 32, triangles) out;

struct _5
{
    vec4 _m0;
    vec4 _m1;
};

struct _9
{
    uvec3 _m0;
    bool _m1;
    uint _m2;
};

struct _14
{
    _5 _m0[64];
    _9 _m1[32];
    uint _m2;
    uint _m3;
};

layout(location = 0) out vec4 _69[64];
layout(location = 1) perprimitiveEXT out uint _75[32];
shared _14 _17;
shared float _19[4];
shared uint _77;
shared uint _78;

uint _21(uint _23, uint _24)
{
    return _23 % ((_24 == 0u) ? 1u : _24);
}

uint _31(uint _32, uint _33)
{
    return _32 / ((_33 == 0u) ? 1u : _33);
}

vec4 _40(uint _39)
{
    return vec4(float(_21(_39, 8u)), float(_31(_39, 8u)), 0.0, 1.0);
}

void main()
{
    uvec2 _118 = uvec2(4294967295u);
    uvec2 _154 = uvec2(4294967295u);
    uint _95 = min((gl_WorkGroupID.x + 3u), 64u);
    uint _96 = _95 - 2u;
    _19[_21(gl_LocalInvocationIndex, 4u)] = 1.0;
    if (gl_LocalInvocationIndex == 0u)
    {
        _77 = _95;
        _78 = _96;
    }
    barrier();
    SetMeshOutputsEXT(min(_77, 64u), min(_78, 32u));
    uint _87 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(equal(uvec2(0u), _118)))
        {
            break;
        }
        _118 -= uvec2(uint(_118.y == 0u), 1u);
        if (!(_87 < _95))
        {
            break;
        }
        vec4 _140 = _40(_87);
        _140.y = -_140.y;
        gl_MeshVerticesEXT[_87].gl_Position = _140;
        _69[_87] = vec4(1.0, 0.5, 0.25, 1.0);
        _87 += 16u;
        continue;
    }
    uint _90 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(equal(uvec2(0u), _154)))
        {
            break;
        }
        _154 -= uvec2(uint(_154.y == 0u), 1u);
        if (!(_90 < _96))
        {
            break;
        }
        gl_PrimitiveTriangleIndicesEXT[_90] = uvec3(_90, _90 + 1u, _90 + 2u);
        gl_MeshPrimitivesEXT[_90].gl_CullPrimitiveEXT = false;
        _75[_90] = (gl_WorkGroupID.x * 32u) + _90;
        _90 += 16u;
        continue;
    }
}


/////////////////////////////////////
// Entry point: "ms_staged" (mesh) //
/////////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 64, max_primitives = 32, triangles) out;

struct _5
{
    vec4 _m0;
    vec4 _m1;
};

struct _9
{
    uvec3 _m0;
    bool _m1;
    uint _m2;
};

struct _14
{
    _5 _m0[64];
    _9 _m1[32];
    uint _m2;
    uint _m3;
};

layout(location = 0) out vec4 _209[64];
layout(location = 1) perprimitiveEXT out uint _215[32];
shared _14 _17;

uint _21(uint _23, uint _24)
{
    return _23 % ((_24 == 0u) ? 1u : _24);
}

uint _31(uint _32, uint _33)
{
    return _32 / ((_33 == 0u) ? 1u : _33);
}

vec4 _40(uint _39)
{
    return vec4(float(_21(_39, 8u)), float(_31(_39, 8u)), 0.0, 1.0);
}

void _216()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _17._m2 = 3u;
        _17._m3 = 1u;
    }
    barrier();
    if (gl_LocalInvocationIndex < _17._m2)
    {
        _17._m0[gl_LocalInvocationIndex]._m0 = _40(gl_LocalInvocationIndex);
        _17._m0[gl_LocalInvocationIndex]._m1 = vec4(1.0);
    }
    if (gl_LocalInvocationIndex == 0u)
    {
        _17._m1[0u]._m0 = uvec3(0u, 1u, 2u);
        _17._m1[0u]._m1 = false;
        _17._m1[0u]._m2 = 7u;
        return;
    }
    else
    {
        return;
    }
}

void main()
{
    _216();
    barrier();
    uint _249 = min(_17._m2, 64u);
    uint _252 = min(_17._m3, 32u);
    SetMeshOutputsEXT(_249, _252);
    for (uint _243 = gl_LocalInvocationIndex; _243 < _249; _243 += 16u)
    {
        gl_MeshVerticesEXT[_243].gl_Position = _17._m0[_243]._m0;
        gl_MeshVerticesEXT[_243].gl_Position.y = -_17._m0[_243]._m0.y;
        _209[_243] = _17._m0[_243]._m1;
    }
    for (uint _244 = gl_LocalInvocationIndex; _244 < _252; _244 += 16u)
    {
        gl_PrimitiveTriangleIndicesEXT[_244] = _17._m1[_244]._m0;
        gl_MeshPrimitivesEXT[_244].gl_CullPrimitiveEXT = _17._m1[_244]._m1;
        _215[_244] = _17._m1[_244]._m2;
    }
}


///////////////////////////////////
// Entry point: "fs_main" (frag) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require

struct _5
{
    vec4 _m0;
    vec4 _m1;
};

struct _9
{
    uvec3 _m0;
    bool _m1;
    uint _m2;
};

struct _14
{
    _5 _m0[64];
    _9 _m1[32];
    uint _m2;
    uint _m3;
};

layout(location = 0) in vec4 _299;
layout(location = 1) flat perprimitiveEXT in uint _301;
layout(location = 0) out vec4 _303;

void main()
{
    _303 = _5(gl_FragCoord, _299)._m1 * float(_301);
}

