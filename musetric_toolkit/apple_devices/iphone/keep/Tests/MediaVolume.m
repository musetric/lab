#import "MediaVolume.h"

#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>

static BOOL ArgumentIs(Method method, unsigned int index, const char *expected) {
  char *type = method_copyArgumentType(method, index);
  BOOL same = type != NULL && strcmp(type, expected) == 0;
  free(type);
  return same;
}

NSString *ReadMediaVolume(float *volume) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    dlopen("/System/Library/PrivateFrameworks/MediaExperience.framework/MediaExperience", RTLD_LAZY);
    dlopen("/System/Library/PrivateFrameworks/Celestial.framework/Celestial", RTLD_LAZY);
  });
  Class controllerClass = NSClassFromString(@"AVSystemController");
  if (controllerClass == Nil) {
    return @"no AVSystemController";
  }
  SEL sharedSelector = NSSelectorFromString(@"sharedAVSystemController");
  Method shared = class_getClassMethod(controllerClass, sharedSelector);
  if (shared == NULL || method_getNumberOfArguments(shared) != 2) {
    return @"no +[AVSystemController sharedAVSystemController]";
  }
  char *sharedReturn = method_copyReturnType(shared);
  BOOL returnsObject = sharedReturn != NULL && sharedReturn[0] == '@';
  free(sharedReturn);
  if (!returnsObject) {
    return @"+[AVSystemController sharedAVSystemController] returns no object";
  }
  SEL getSelector = NSSelectorFromString(@"getVolume:forCategory:");
  Method get = class_getInstanceMethod(controllerClass, getSelector);
  if (get == NULL || method_getNumberOfArguments(get) != 4 || !ArgumentIs(get, 2, "^f") ||
      !ArgumentIs(get, 3, "@")) {
    return @"no -[AVSystemController getVolume:(float *) forCategory:(NSString *)]";
  }
  char *getReturn = method_copyReturnType(get);
  BOOL returnsBool = getReturn != NULL && (strcmp(getReturn, "B") == 0 || strcmp(getReturn, "c") == 0);
  free(getReturn);
  if (!returnsBool) {
    return @"-[AVSystemController getVolume:forCategory:] returns no BOOL";
  }
  id controller = ((id(*)(id, SEL))objc_msgSend)(controllerClass, sharedSelector);
  if (controller == nil) {
    return @"no shared AVSystemController";
  }
  float value = -1;
  BOOL read = ((BOOL(*)(id, SEL, float *, NSString *))objc_msgSend)(controller, getSelector, &value, @"Audio/Video");
  if (!read || !isfinite(value) || value < 0 || value > 1) {
    return [NSString stringWithFormat:@"AVSystemController read %d, %f", read, value];
  }
  *volume = value;
  return nil;
}
