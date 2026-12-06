#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _7
{
    uint _m0;
    float _m1;
};

struct _12
{
    uint _m0;
    float _m1;
    uint _m2;
    uint _m3;
    uint _m4;
    uint _m5;
    uint _m6;
    vec2 _m7;
    bool _m8;
    mat4x3 _m9;
    mat4x3 _m10;
};

struct _13
{
    uint _m0;
    uint _m1;
    float _m2;
    float _m3;
    vec3 _m4;
    vec3 _m5;
};

layout(set = 0, binding = 1, std430) buffer _25_24
{
    _7 _m0;
} _24;

layout(set = 0, binding = 0) uniform accelerationStructureEXT _22;

rayQueryEXT _14;
uint _18 = 0u;
float _21 = 0.0;

void _40(rayQueryEXT _41, accelerationStructureEXT _42, _13 _43, inout uint _44, out float _45)
{
    bool _70 = (_43._m0 & 256u) != 0u;
    bool _78 = (_43._m0 & 16u) != 0u;
    bool _81 = (_43._m0 & 32u) != 0u;
    bool _89 = (_43._m0 & 1u) != 0u;
    bool _92 = (_43._m0 & 2u) != 0u;
    bool _95 = (_43._m0 & 64u) != 0u;
    bool _98 = (_43._m0 & 128u) != 0u;
    _45 = _43._m3;
    if (((((((!((((((_92 && _89) || (_98 && _89)) || (_98 && _92)) || (_98 && _95)) || (_95 && _89)) || (_95 && _92))) && (_43._m2 <= _43._m3)) && (_43._m2 >= 0.0)) && (!(any(isnan(_43._m4)) || any(isinf(_43._m4))))) && (!(any(isnan(_43._m5)) || any(isinf(_43._m5))))) && (!(((_43._m0 & 512u) != 0u) && _70))) && (!(((_78 && _70) || (_81 && _70)) || (_81 && _78))))
    {
        rayQueryInitializeEXT(_41, _42, _43._m0, _43._m1, _43._m4, _43._m2, _43._m5, _43._m3);
        _44 = 1u;
    }
    else
    {
    }
}

bool _145(rayQueryEXT _146, inout uint _147)
{
    bool _149 = false;
    if ((!((_147 & 4u) != 0u)) && ((_147 & 1u) != 0u))
    {
        bool _161 = rayQueryProceedEXT(_146);
        _149 = _161;
        _147 |= (_161 ? 2u : 6u);
    }
    return _149;
}

_12 _176(rayQueryEXT _177, uint _178)
{
    _12 _181 = _12(0u, 0.0, 0u, 0u, 0u, 0u, 0u, vec2(0.0), false, mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)), mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)));
    if ((!((_178 & 4u) != 0u)) && ((_178 & 2u) != 0u))
    {
        uint _191 = rayQueryGetIntersectionTypeEXT(_177, bool(0u));
        uint _193 = (_191 == 0u) ? 1u : 3u;
        _181._m0 = _193;
        if (_193 != 0u)
        {
            uint _199 = rayQueryGetIntersectionInstanceCustomIndexEXT(_177, bool(0u));
            uint _200 = rayQueryGetIntersectionInstanceIdEXT(_177, bool(0u));
            uint _201 = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(_177, bool(0u));
            uint _202 = rayQueryGetIntersectionGeometryIndexEXT(_177, bool(0u));
            uint _203 = rayQueryGetIntersectionPrimitiveIndexEXT(_177, bool(0u));
            mat4x3 _204 = rayQueryGetIntersectionObjectToWorldEXT(_177, bool(0u));
            mat4x3 _205 = rayQueryGetIntersectionWorldToObjectEXT(_177, bool(0u));
            _181._m2 = _199;
            _181._m3 = _200;
            _181._m4 = _201;
            _181._m5 = _202;
            _181._m6 = _203;
            _181._m9 = _204;
            _181._m10 = _205;
            if (_193 == 1u)
            {
                float _219 = rayQueryGetIntersectionTEXT(_177, bool(0u));
                _181._m1 = _219;
                vec2 _221 = rayQueryGetIntersectionBarycentricsEXT(_177, bool(0u));
                bool _222 = rayQueryGetIntersectionFrontFaceEXT(_177, bool(0u));
                _181._m7 = _221;
                _181._m8 = _222;
            }
        }
    }
    return _181;
}

void _234(rayQueryEXT _235, uint _236)
{
    if ((!((_236 & 4u) != 0u)) && ((_236 & 2u) != 0u))
    {
        uint _247 = rayQueryGetIntersectionTypeEXT(_235, bool(0u));
        if (_247 == 0u)
        {
            rayQueryConfirmIntersectionEXT(_235);
        }
    }
}

_12 _252(rayQueryEXT _253, uint _254)
{
    _12 _256 = _12(0u, 0.0, 0u, 0u, 0u, 0u, 0u, vec2(0.0), false, mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)), mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)));
    if (((_254 & 4u) != 0u) && ((_254 & 2u) != 0u))
    {
        uint _265 = rayQueryGetIntersectionTypeEXT(_253, bool(1u));
        _256._m0 = _265;
        if (_265 != 0u)
        {
            uint _270 = rayQueryGetIntersectionInstanceCustomIndexEXT(_253, bool(1u));
            uint _271 = rayQueryGetIntersectionInstanceIdEXT(_253, bool(1u));
            uint _272 = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(_253, bool(1u));
            uint _273 = rayQueryGetIntersectionGeometryIndexEXT(_253, bool(1u));
            uint _274 = rayQueryGetIntersectionPrimitiveIndexEXT(_253, bool(1u));
            mat4x3 _275 = rayQueryGetIntersectionObjectToWorldEXT(_253, bool(1u));
            mat4x3 _276 = rayQueryGetIntersectionWorldToObjectEXT(_253, bool(1u));
            _256._m2 = _270;
            _256._m3 = _271;
            _256._m4 = _272;
            _256._m5 = _273;
            _256._m6 = _274;
            _256._m9 = _275;
            _256._m10 = _276;
            float _287 = rayQueryGetIntersectionTEXT(_253, bool(1u));
            _256._m1 = _287;
            if (_265 == 1u)
            {
                vec2 _289 = rayQueryGetIntersectionBarycentricsEXT(_253, bool(1u));
                bool _290 = rayQueryGetIntersectionFrontFaceEXT(_253, bool(1u));
                _256._m7 = _289;
                _256._m8 = _290;
            }
        }
    }
    return _256;
}

_12 _30(vec3 _28, vec3 _29)
{
    uvec2 _131 = uvec2(4294967295u);
    _40(_14, _22, _13(0u, 255u, 0.100000001490116119384765625, 100.0, _28, _29), _18, _21);
    for (;;)
    {
        if (all(equal(uvec2(0u), _131)))
        {
            break;
        }
        _131 -= uvec2(uint(_131.y == 0u), 1u);
        bool _142 = _145(_14, _18);
        if (!_142)
        {
            break;
        }
        if (_176(_14, _18)._m0 == 1u)
        {
            _234(_14, _18);
        }
        continue;
    }
    return _252(_14, _18);
}

bool _298(vec3 _296, vec3 _297)
{
    uvec2 _308 = uvec2(4294967295u);
    _40(_14, _22, _13(4u, 255u, 0.100000001490116119384765625, 100.0, _296, _297), _18, _21);
    for (;;)
    {
        if (all(equal(uvec2(0u), _308)))
        {
            break;
        }
        _308 -= uvec2(uint(_308.y == 0u), 1u);
        bool _319 = _145(_14, _18);
        if (!_319)
        {
            break;
        }
        continue;
    }
    return _252(_14, _18)._m0 != 0u;
}

void _354(rayQueryEXT _355, uint _356, float _357, float _358)
{
    if ((!((_356 & 4u) != 0u)) && ((_356 & 2u) != 0u))
    {
        uint _371 = rayQueryGetIntersectionTypeEXT(_355, bool(0u));
        float _373 = rayQueryGetRayTMinEXT(_355);
        uint _374 = rayQueryGetIntersectionTypeEXT(_355, bool(1u));
        float _361;
        if (_374 == 0u)
        {
            _361 = _358;
        }
        else
        {
            float _380 = rayQueryGetIntersectionTEXT(_355, bool(1u));
            _361 = _380;
        }
        if (((_357 >= _373) && (_357 <= _361)) && (_371 == 1u))
        {
            rayQueryGenerateIntersectionEXT(_355, _357);
        }
    }
}

void _390(rayQueryEXT _391, uint _392)
{
    if ((!((_392 & 4u) != 0u)) && ((_392 & 2u) != 0u))
    {
        rayQueryTerminateEXT(_391);
    }
}

void main()
{
    _12 _339 = _30(vec3(0.0), vec3(0.0, 1.0, 0.0));
    bool _343 = _298(vec3(0.0) + (vec3(0.0, 1.0, 0.0) * _339._m1), vec3(0.0, 0.0, 1.0));
    vec3 _344 = -vec3(0.0, 1.0, 0.0);
    _40(_14, _22, _13(0u, 255u, 0.100000001490116119384765625, 100.0, vec3(0.0), _344), _18, _21);
    if (_176(_14, _18)._m0 == 3u)
    {
        _354(_14, _18, 10.0, _21);
    }
    else
    {
        _390(_14, _18);
    }
    _24._m0._m0 = uint(!_343);
    _24._m0._m1 = _339._m1;
}

